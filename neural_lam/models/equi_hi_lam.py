"""
Equivariant Hi-LAM: the hierarchical model of hi_lam with scalar and vector
channels (neural_lam.equivariant), optionally with semi-Lagrangian transport blocks
on selected mesh levels.

Inputs are split into invariant scalars and horizontal vectors:

* vectors: the wind pairs of the state (default u_10m, v_10m) at t and t-1, in
  physical units (mean included) divided by a common scale; the displacement
  (--synthetic_shift forcing channels or the --advect displacement, km / 5); with
  --advect also the warped wind; on the boundary the wind pairs of every window of
  the boundary forcing;
* scalars: all other state, forcing and static inputs, and |vector|^2.

The graph enters only through edge lengths and edge directions (graph features
[length, dx, dy] with dx, dy in the graph projection, x east, y north) and, for the
transport blocks, the mesh node positions. No absolute position is an input, so the
network commutes with rotations of the horizontal plane up to the lattice of the
mesh and the domain shape. The wind tendency is a vector output; the other
variables are scalar outputs.
"""

# Standard library
from typing import Union

# Third-party
import torch
from torch import nn

# Local
from .. import utils
from ..config import NeuralLAMConfig
from ..datastore import BaseDatastore
from ..equivariant import (
    CLinear,
    EquiInteractionNet,
    TransportBlock,
    TransportGraphs,
    gaussian_edge_weights,
    mesh_displacements,
    edge_frame,
    sq_norm,
)
from ..graph_data import GraphSizes
from .base_graph_model import ADVECT_DISP_SCALE_KM
from .base_hi_graph_model import BaseHiGraphModel

# Modules of the parent classes that this model replaces
_UNUSED_MODULES = (
    "interior_embedder",
    "boundary_embedder",
    "pre_mesh_proj",
    "post_mesh_proj",
    "g2m_embedder",
    "m2g_embedder",
    "g2m_gnn",
    "encoding_grid_mlp",
    "m2g_gnn",
    "output_map",
    "gate_map",
    "mesh_embedders",
    "mesh_same_embedders",
    "mesh_up_embedders",
    "mesh_down_embedders",
    "mesh_init_gnns",
    "mesh_read_gnns",
)


class EquiHiLAM(BaseHiGraphModel):
    """Hi-LAM with SO(2)-equivariant scalar/vector message passing."""

    def __init__(
        self,
        args,
        config: NeuralLAMConfig,
        datastore: BaseDatastore,
        datastore_boundary: Union[BaseDatastore, None],
        graph_sizes: GraphSizes,
    ):
        super().__init__(
            args,
            config=config,
            datastore=datastore,
            datastore_boundary=datastore_boundary,
            graph_sizes=graph_sizes,
        )
        for name in _UNUSED_MODULES:
            if hasattr(self, name):
                delattr(self, name)
        if self.output_std or self.num_quantiles > 0:
            raise ValueError("equi_hi_lam predicts a deterministic state only")
        if self.noise_dim > 0:
            raise ValueError("equi_hi_lam has no noise inputs")
        if len(self.gated_indices) > 0:
            raise ValueError("equi_hi_lam does not implement gated features")
        if not self.boundary_forced:
            raise ValueError("equi_hi_lam needs a boundary datastore")
        if args.hidden_dim_grid not in (None, args.hidden_dim):
            raise ValueError("equi_hi_lam uses one hidden_dim for grid and mesh")

        dim = args.hidden_dim
        vdim = args.equi_vector_dim
        hl = args.hidden_layers
        levels = self.graph_sizes.num_levels
        self.synthetic = getattr(args, "synthetic_shift", None) is not None

        # -- vector pairs of the state and of the boundary forcing --
        state_names = list(datastore.get_vars_names(category="state"))
        pairs = [p.split(",") for p in args.equi_vector_pairs]
        pairs = [p for p in pairs if p[0] in state_names and p[1] in state_names]
        if not pairs:
            raise ValueError(
                f"No --equi_vector_pairs among the state variables {state_names}"
            )
        num_state = len(state_names)
        vec_idx = [state_names.index(n) for p in pairs for n in p]
        scalar_idx = [i for i in range(num_state) if i not in vec_idx]
        self.register_buffer("scalar_state_idx", torch.tensor(scalar_idx), False)
        self.register_buffer(
            "vec_state_idx", torch.tensor(vec_idx).view(-1, 2), False
        )
        # inverse permutation of [scalar outputs, vector outputs (x, y per pair)]
        order = torch.tensor(scalar_idx + vec_idx)
        self.register_buffer("out_perm", torch.argsort(order), False)

        # -- all-or-nothing fields (cloud water, rain; docs 2o) --
        # --equi_gate_vars: per-cell gate on the state, new = p * A with cloud
        # probability p (binary cross-entropy on x > threshold) and amount A >= 0;
        # evaluation outputs the thresholded mask times A (exact zeros).
        # --equi_cloud_inputs: mask and log amount of these variables as inputs.
        gate_vars = list(getattr(args, "equi_gate_vars", None) or [])
        gate_thr = list(getattr(args, "equi_gate_thresholds", None) or [])
        if len(gate_vars) != len(gate_thr):
            raise ValueError("--equi_gate_vars and --equi_gate_thresholds differ in length")
        for v in gate_vars:
            if v not in state_names or state_names.index(v) in vec_idx:
                raise ValueError(f"--equi_gate_vars: {v} is not a scalar state variable")
        self.cloud_inputs = bool(getattr(args, "equi_cloud_inputs", False))
        if self.cloud_inputs and not gate_vars:
            raise ValueError("--equi_cloud_inputs needs --equi_gate_vars")
        self.use_gate = bool(gate_vars) and not getattr(args, "equi_no_gate", False)
        self.gate_eval = getattr(args, "equi_gate_eval", "hard")
        self.gate_bce_weight = getattr(args, "equi_gate_bce_weight", 1.0)
        self.gate_log_weight = getattr(args, "equi_gate_log_weight", 0.1)
        self.register_buffer(
            "gate_idx", torch.tensor([state_names.index(v) for v in gate_vars],
                                     dtype=torch.long), False
        )
        self.register_buffer("gate_thr", torch.tensor(gate_thr, dtype=torch.float32), False)
        self._gate_aux = None
        num_pairs = len(pairs)
        # common physical scale per pair (state and tendency)
        s_std = self.state_std[self.vec_state_idx]  # (P, 2)
        d_std = self.diff_std[self.vec_state_idx] * s_std
        self.register_buffer(
            "vec_scale", s_std.pow(2).mean(-1).sqrt(), False
        )  # (P,)
        self.register_buffer(
            "vec_diff_scale", d_std.pow(2).mean(-1).sqrt(), False
        )

        bnd_names = list(datastore_boundary.get_vars_names(category="forcing"))
        window = args.num_past_boundary_steps + args.num_future_boundary_steps + 1
        b_stats = datastore_boundary.get_standardization_dataarray(
            category="forcing"
        )
        b_mean = torch.tensor(b_stats.forcing_mean.values, dtype=torch.float32)
        b_std = torch.tensor(b_stats.forcing_std.values, dtype=torch.float32)
        b_cols, b_scale, b_offset, b_pair = [], [], [], []
        for p_i, p in enumerate(pairs):
            if p[0] not in bnd_names or p[1] not in bnd_names:
                continue
            j = [bnd_names.index(n) for n in p]
            for w in range(window):
                b_cols.append([jj * window + w for jj in j])
                b_scale.append([float(b_std[jj]) for jj in j])
                b_offset.append([float(b_mean[jj]) for jj in j])
                b_pair.append(p_i)
        self.register_buffer(
            "bnd_vec_cols", torch.tensor(b_cols, dtype=torch.long).view(-1, 2), False
        )
        self.register_buffer(
            "bnd_vec_std", torch.tensor(b_scale).view(-1, 2), False
        )
        self.register_buffer(
            "bnd_vec_mean", torch.tensor(b_offset).view(-1, 2), False
        )
        self.register_buffer(
            "bnd_vec_div",
            self.vec_scale[torch.tensor(b_pair, dtype=torch.long)]
            if b_pair
            else torch.zeros(0),
            False,
        )
        num_bnd_vec = len(b_cols)
        flat_vec_cols = set(c for cc in b_cols for c in cc)
        enc_dim = (
            len(bnd_names) * window
            + self.time_delta_enc_dim * window
        )
        self.register_buffer(
            "bnd_scalar_cols",
            torch.tensor([c for c in range(enc_dim) if c not in flat_vec_cols]),
            False,
        )

        # -- input dimensions --
        static_dim = self.interior_static_features.shape[1]
        advect_extra = num_state + 2 if self.advect != "none" else 0
        forcing_dim = (
            self.interior_dim
            - 2 * num_state
            - static_dim
            - (2 if self.synthetic else 0)
            - advect_extra
        )
        num_vec_in = 2 * num_pairs
        num_scalar_state = num_state - 2 * num_pairs
        scalar_in = 2 * num_scalar_state + forcing_dim + static_dim
        if self.synthetic:
            num_vec_in += 1
        # --equi_no_warp: with --advect, estimate the displacement but do not warp:
        # the displacement is an input (and the transport D), the tendency is
        # relative to X_t
        self.no_warp = bool(getattr(args, "equi_no_warp", False))
        if self.no_warp and self.advect == "none":
            raise ValueError("--equi_no_warp needs --advect")
        if self.advect != "none":
            num_vec_in += 1 if self.no_warp else num_pairs + 1
            if not self.no_warp:
                scalar_in += num_scalar_state
        scalar_in += num_vec_in  # |v|^2 of every input vector
        if self.cloud_inputs:
            scalar_in += 2 * 2 * len(gate_vars)  # mask, log amount; X_t and X_{t-1}
        self.forcing_dim = forcing_dim
        bnd_static_dim = self.boundary_static_features.shape[1]
        bnd_scalar_in = len(self.bnd_scalar_cols) + bnd_static_dim + num_bnd_vec

        blueprint = [dim] * (hl + 1)
        self.eq_interior_embedder = utils.make_mlp([scalar_in] + blueprint)
        self.eq_interior_vec = CLinear(num_vec_in, vdim)
        self.eq_boundary_embedder = utils.make_mlp([bnd_scalar_in] + blueprint)
        self.eq_boundary_vec = CLinear(max(num_bnd_vec, 1), vdim)
        self.num_bnd_vec = num_bnd_vec
        self.eq_grid_mlp = utils.make_mlp([dim] + blueprint)

        # learned initial scalars of the mesh nodes, one vector per level
        self.eq_mesh_init = nn.Parameter(torch.zeros(levels, dim))

        # edge embedders: input is the edge length (scaled by the longest edge)
        def length_mlp():
            return utils.make_mlp([1] + blueprint)

        self.eq_g2m_embedder = length_mlp()
        self.eq_m2g_embedder = length_mlp()
        self.eq_same_embedders = nn.ModuleList([length_mlp() for _ in range(levels)])
        self.eq_up_embedders = nn.ModuleList(
            [length_mlp() for _ in range(levels - 1)]
        )
        self.eq_down_embedders = nn.ModuleList(
            [length_mlp() for _ in range(levels - 1)]
        )

        def gnn(**kw):
            return EquiInteractionNet(dim, vdim, hidden_layers=hl, **kw)

        self.eq_g2m = gnn(
            update_edges=False, num_rec=self.num_grid_connected_mesh_nodes
        )
        # --equi_m2g_vectors interp: the grid vectors interpolate the mesh vectors
        # (no mesh-scale imprint in the wind, see EquiInteractionNet); gauss: with
        # fixed Gaussian weights of the m2g edge length (--equi_m2g_sigma_km)
        self.m2g_sigma_km = getattr(args, "equi_m2g_sigma_km", 0.45)
        self._m2g_weight_cache = {}
        self.eq_m2g = gnn(
            update_edges=False,
            num_rec=self.num_interior_nodes,
            vector_mode=getattr(args, "equi_m2g_vectors", "full"),
        )
        self.eq_init_gnns = nn.ModuleList([gnn() for _ in range(levels - 1)])
        self.eq_read_gnns = nn.ModuleList(
            [gnn(update_edges=False) for _ in range(levels - 1)]
        )
        layers = args.processor_layers

        def stack(n):
            return nn.ModuleList(
                [nn.ModuleList([gnn() for _ in range(n)]) for _ in range(layers)]
            )

        self.eq_down_gnns = stack(levels - 1)
        self.eq_down_same = stack(levels)
        self.eq_up_gnns = stack(levels - 1)
        self.eq_up_same = stack(levels)

        # semi-Lagrangian transport blocks, after the up sweep of every layer
        self.transport_levels = list(args.equi_transport_levels or [])
        for level in self.transport_levels:
            if not 0 <= level < levels:
                raise ValueError(f"--equi_transport_levels: no level {level}")
        self.transport_radius_km = args.equi_transport_radius_km
        # --equi_transport_fixed_disp: D = the given displacement (synthetic d, or
        # the --advect estimate averaged onto the mesh nodes), transport only after
        # the last processor layer (each block moves its level by D once)
        self.transport_fixed = bool(getattr(args, "equi_transport_fixed_disp", False))
        if self.transport_fixed and not (self.synthetic or self.advect != "none"):
            raise ValueError(
                "--equi_transport_fixed_disp needs --synthetic_shift or --advect"
            )
        self._transport_graphs = TransportGraphs()
        self.eq_transport = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        str(level): TransportBlock(
                            dim,
                            vdim,
                            heads=args.equi_transport_heads,
                            sigma_km=args.equi_transport_sigma_km[i]
                            if args.equi_transport_sigma_km
                            else 1.0,
                            disp_scale_km=ADVECT_DISP_SCALE_KM,
                            hidden_layers=hl,
                            fixed_disp=self.transport_fixed,
                        )
                        for i, level in enumerate(self.transport_levels)
                    }
                    if not self.transport_fixed or layer == layers - 1
                    else {}
                )
                for layer in range(layers)
            ]
        )

        self.eq_out_scalar = utils.make_mlp(
            [dim] + [dim] * hl + [num_scalar_state], layer_norm=False
        )
        self.eq_out_vec = CLinear(vdim, num_pairs)
        if self.use_gate:
            self.eq_gate = utils.make_mlp(
                [dim] + [dim] * hl + [len(gate_vars)], layer_norm=False
            )

    # ------------------------------------------------------------------
    def _state_vectors(self, state):
        """(B, N, S) standardized state -> (B, N, P, 2) wind pairs, physical
        units divided by the pair scale."""
        idx = self.vec_state_idx
        phys = state[..., idx] * self.state_std[idx] + self.state_mean[idx]
        return phys / self.vec_scale[:, None]

    def _edges(self, features, edge_index):
        """Edge length (E, 1) and unit vector (E, 2) from graph features."""
        return features[:, :1], edge_frame(features[:, 1:3].float())

    def _gate_phys(self, state):
        """physical values (B, N, G) of the gated variables of a standardized state"""
        idx = self.gate_idx
        return state[..., idx].float() * self.state_std[idx] + self.state_mean[idx]

    def _cloud_features(self, state):
        """(B, N, 2G): mask (x > threshold) and (log(x + eps) - log(threshold)) / 5"""
        x = self._gate_phys(state)
        eps = self.gate_thr / 10
        mask = (x > self.gate_thr).float()
        lg = (torch.log(x.clamp(min=0) + eps) - torch.log(self.gate_thr)) / 5.0
        return torch.cat((mask, lg), dim=-1)

    def _apply_gate(self, new_state, grid_s):
        """
        new = p * A for the gated variables (thresholded mask * A in evaluation,
        unless --equi_gate_eval soft), with A >= 0 the warped state plus the
        tendency through a smooth ReLU at the scale of the threshold, and p from
        a gate head on the decoded grid scalars. Returns (new_state, (logits, A))
        packed as (B, N, 2G) for the loss (see common_step).
        """
        idx = self.gate_idx
        thr = self.gate_thr
        x = self._gate_phys(new_state)
        amount = thr * nn.functional.softplus(x / thr)
        logits = self.eq_gate(grid_s).float()
        if self.training or self.gate_eval == "soft":
            out = torch.sigmoid(logits) * amount
        else:
            out = (logits > 0).float() * amount
        new_state = new_state.clone()
        new_state[..., idx] = (
            (out - self.state_mean[idx]) / self.state_std[idx]
        ).to(new_state.dtype)
        return new_state, torch.cat((logits, amount), dim=-1)

    def common_step(self, batch, num_members=1):
        """As ARModel.common_step; the gate outputs (logits, amounts) come back
        through pred_std and are set aside for compute_loss."""
        prediction, target, pred_std, times = super().common_step(batch, num_members)
        g = self.gate_idx.numel()
        if (
            self.use_gate
            and isinstance(pred_std, torch.Tensor)
            and pred_std.dim() == 4
            and pred_std.shape[-1] == 2 * g
        ):
            self._gate_aux = pred_std
            pred_std = self.per_var_std
        else:
            self._gate_aux = None
        return prediction, target, pred_std, times

    def compute_loss(self, prediction, target, pred_std):
        """ARModel.compute_loss plus, with the gate, binary cross-entropy of the
        gate on target > threshold and the squared error of log A in cells that
        are cloudy in the target (weights --equi_gate_bce_weight,
        --equi_gate_log_weight), summed over the gated variables."""
        loss_val, terms = super().compute_loss(prediction, target, pred_std)
        aux, self._gate_aux = self._gate_aux, None
        if aux is None:
            return loss_val, terms
        g = self.gate_idx.numel()
        logits, amount = aux[..., :g].float(), aux[..., g:].float()
        x = self._gate_phys(target)  # (B, steps, N, G)
        y = (x > self.gate_thr).float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="none"
        ).mean(-2)  # (B, steps, G)
        eps = self.gate_thr / 10
        sq = (torch.log(amount + eps) - torch.log(x.clamp(min=0) + eps)) ** 2
        log_err = (sq * y).sum(-2) / y.sum(-2).clamp(min=1)  # (B, steps, G)
        extra = self.gate_bce_weight * bce.sum(-1) + self.gate_log_weight * log_err.sum(-1)
        prefix = "train" if self.training else "val"
        self.log(f"{prefix}_gate_bce", bce.mean(), sync_dist=True,
                 batch_size=target.shape[0])
        self.log(f"{prefix}_gate_log_err", log_err.mean(), sync_dist=True,
                 batch_size=target.shape[0])
        return loss_val + extra.to(loss_val.dtype), terms

    def _m2g_weights(self, graph):
        """Fixed Gaussian decoder weights (E,) of --equi_m2g_vectors gauss. The
        edge features are lengths divided by the longest mesh edge; the metres per
        feature unit come from the level-0 mesh edges and node positions (m)."""
        feat = graph["m2g_features"]
        key = (id(feat), tuple(feat.shape), str(feat.device))
        if key not in self._m2g_weight_cache:
            pos = graph["mesh_static_features"][0].double()
            ei = graph["m2m_edge_index"][0]
            ei = ei - ei.min()
            d_m = (pos[ei[1]] - pos[ei[0]]).norm(dim=-1)
            f = graph["m2m_features"][0][:, 0].double()
            m_per_unit = (d_m / f).median()
            length_km = graph["m2g_features"][:, 0].double() * m_per_unit / 1000.0
            self._m2g_weight_cache[key] = gaussian_edge_weights(
                length_km, graph["m2g_edge_index"], self.num_interior_nodes,
                self.m2g_sigma_km,
            )
        return self._m2g_weight_cache[key]

    def _level_transport(self, level, device):
        pos = self.current_graph["mesh_static_features"][level]
        return self._transport_graphs.get(
            pos, self.transport_radius_km, device
        )

    def predict_step(
        self, prev_state, prev_prev_state, forcing, boundary_forcing, disp=None
    ):
        """X_{t-1}, X_t -> X_{t+1}, see BaseGraphModel.predict_step."""
        if self.current_graph is None:
            raise RuntimeError("Graph data has not been set for the batch")
        graph = self.current_graph
        B = prev_state.shape[0]
        sidx = self.scalar_state_idx

        static_i = (
            self.current_interior_static_features
            if getattr(self, "current_interior_static_features", None)
            is not None
            else self.interior_static_features
        )
        if self.advect != "none" and not self.no_warp:
            base_state, disp = self.advect_state(
                prev_state, prev_prev_state, boundary_forcing, disp
            )
        else:
            base_state = prev_state
            if self.advect != "none" and disp is None:
                disp = self.estimate_displacement(
                    prev_prev_state, prev_state, boundary_forcing
                )

        # -- interior inputs --
        vecs = [self._state_vectors(prev_state), self._state_vectors(prev_prev_state)]
        scal = [prev_state[..., sidx], prev_prev_state[..., sidx]]
        d_km = None
        if self.synthetic:
            # uniform per sample: (B, 2) km per step
            d_km = forcing[..., -2:].float().mean(dim=1) * 5.0
            scal.append(forcing[..., :-2])
            vecs.append(forcing[..., None, -2:])  # displacement / 5 km
        else:
            scal.append(forcing)
        if self.advect != "none":
            if not self.no_warp:
                scal.append(base_state[..., sidx])
                vecs.append(self._state_vectors(base_state))
            vecs.append((disp / ADVECT_DISP_SCALE_KM)[..., None, :].to(prev_state.dtype))
        vec_i = torch.cat(vecs, dim=-2).to(prev_state.dtype)
        if self.cloud_inputs:
            scal.append(self._cloud_features(prev_state).to(prev_state.dtype))
            scal.append(self._cloud_features(prev_prev_state).to(prev_state.dtype))
        scal.append(self.expand_to_batch(static_i, B))
        scal.append(sq_norm(vec_i))
        s_int = self.eq_interior_embedder(torch.cat(scal, dim=-1))
        v_int = self.eq_interior_vec(vec_i)

        # -- boundary inputs --
        bvec_raw = boundary_forcing[..., self.bnd_vec_cols]  # (B, Nb, Pb, 2)
        bvec = (bvec_raw * self.bnd_vec_std + self.bnd_vec_mean) / self.bnd_vec_div[
            :, None
        ]
        benc = self.encode_forcing_time_deltas(boundary_forcing)
        static_b = (
            self.current_boundary_static_features
            if self.current_boundary_static_features is not None
            else self.boundary_static_features
        )
        s_bnd = self.eq_boundary_embedder(
            torch.cat(
                (
                    benc[..., self.bnd_scalar_cols],
                    self.expand_to_batch(static_b, B),
                    sq_norm(bvec),
                ),
                dim=-1,
            )
        )
        if self.num_bnd_vec > 0:
            v_bnd = self.eq_boundary_vec(bvec.to(s_bnd.dtype))
        else:
            v_bnd = s_bnd.new_zeros(*s_bnd.shape[:2], v_int.shape[-2], 2)

        grid = (torch.cat((s_int, s_bnd), 1), torch.cat((v_int, v_bnd), 1))

        # -- mesh nodes --
        vdim = v_int.shape[-2]
        sizes = self.graph_sizes.mesh_level_sizes
        mesh = [
            (
                self.eq_mesh_init[lvl].expand(B, n, -1).to(s_int.dtype),
                s_int.new_zeros(B, n, vdim, 2),
            )
            for lvl, n in enumerate(sizes)
        ]

        # -- edges --
        def emb(embedder, features, index):
            length, e_hat = self._edges(features, index)
            return self.expand_to_batch(embedder(length), B), e_hat

        g2m_rep, g2m_e = emb(
            self.eq_g2m_embedder, graph["g2m_features"], graph["g2m_edge_index"]
        )
        m2g_rep, m2g_e = emb(
            self.eq_m2g_embedder, graph["m2g_features"], graph["m2g_edge_index"]
        )
        same = [
            emb(e, f, i)
            for e, f, i in zip(
                self.eq_same_embedders,
                graph["m2m_features"],
                graph["m2m_edge_index"],
            )
        ]
        up = [
            emb(e, f, i)
            for e, f, i in zip(
                self.eq_up_embedders,
                graph["mesh_up_features"],
                graph["mesh_up_edge_index"],
            )
        ]
        down = [
            emb(e, f, i)
            for e, f, i in zip(
                self.eq_down_embedders,
                graph["mesh_down_features"],
                graph["mesh_down_edge_index"],
            )
        ]
        same_rep = [r for r, _ in same]
        up_rep = [r for r, _ in up]
        down_rep = [r for r, _ in down]
        same_ei = graph["m2m_edge_index"]
        up_ei = graph["mesh_up_edge_index"]
        down_ei = graph["mesh_down_edge_index"]

        # -- transport displacement on the mesh nodes (--advect) --
        mesh_disp = None
        if self.transport_fixed and not self.synthetic:
            mesh_disp = mesh_displacements(
                disp.float(),
                self.num_interior_nodes,
                graph["g2m_edge_index"],
                sizes,
                graph["mesh_up_edge_index"],
            )

        # -- encode --
        mesh[0] = self.eq_g2m(
            grid, mesh[0], g2m_rep, graph["g2m_edge_index"], g2m_e
        )
        grid_s = s_int + self.eq_grid_mlp(s_int)
        grid_rep = (grid_s, v_int)

        # -- mesh init (up) --
        for lvl, gnn in enumerate(self.eq_init_gnns, start=1):
            mesh[lvl], up_rep[lvl - 1] = gnn(
                mesh[lvl - 1], mesh[lvl], up_rep[lvl - 1], up_ei[lvl - 1],
                up[lvl - 1][1],
            )

        # -- processor --
        top = len(mesh) - 1
        for layer in range(len(self.eq_down_gnns)):
            downs, d_same = self.eq_down_gnns[layer], self.eq_down_same[layer]
            ups, u_same = self.eq_up_gnns[layer], self.eq_up_same[layer]
            mesh[top], same_rep[top] = d_same[top](
                mesh[top], mesh[top], same_rep[top], same_ei[top], same[top][1]
            )
            for lvl in range(top - 1, -1, -1):
                node, down_rep[lvl] = downs[lvl](
                    mesh[lvl + 1], mesh[lvl], down_rep[lvl], down_ei[lvl],
                    down[lvl][1],
                )
                mesh[lvl], same_rep[lvl] = d_same[lvl](
                    node, node, same_rep[lvl], same_ei[lvl], same[lvl][1]
                )
            mesh[0], same_rep[0] = u_same[0](
                mesh[0], mesh[0], same_rep[0], same_ei[0], same[0][1]
            )
            for lvl in range(1, top + 1):
                node, up_rep[lvl - 1] = ups[lvl - 1](
                    mesh[lvl - 1], mesh[lvl], up_rep[lvl - 1], up_ei[lvl - 1],
                    up[lvl - 1][1],
                )
                mesh[lvl], same_rep[lvl] = u_same[lvl](
                    node, node, same_rep[lvl], same_ei[lvl], same[lvl][1]
                )
            for lvl in self.transport_levels:
                if str(lvl) not in self.eq_transport[layer]:
                    continue
                if self.transport_fixed and mesh_disp is not None:
                    d_km = mesh_disp[lvl]
                ei, evec = self._level_transport(lvl, prev_state.device)
                mesh[lvl] = self.eq_transport[layer][str(lvl)](
                    mesh[lvl], ei, evec, disp_km=d_km
                )

        # -- read out (down) --
        for lvl in range(top - 1, -1, -1):
            mesh[lvl] = self.eq_read_gnns[lvl](
                mesh[lvl + 1], mesh[lvl], down_rep[lvl], down_ei[lvl],
                down[lvl][1],
            )

        # -- decode --
        grid_s, grid_v = self.eq_m2g(
            mesh[0], grid_rep, m2g_rep, graph["m2g_edge_index"], m2g_e,
            vec_weight=(
                self._m2g_weights(graph)
                if self.eq_m2g.vector_mode == "gauss"
                else None
            ),
        )

        # -- outputs: scalar tendencies and wind tendency vectors --
        d_scalar = self.eq_out_scalar(grid_s) * self.diff_std[sidx] + self.diff_mean[
            sidx
        ]
        d_vec = self.eq_out_vec(grid_v) * self.vec_diff_scale[:, None]  # phys
        d_vec = d_vec / self.state_std[self.vec_state_idx]  # standardized
        delta = torch.cat((d_scalar, d_vec.flatten(-2)), dim=-1)[..., self.out_perm]
        new_state = self.get_clamped_new_state(delta, base_state)
        if not self.use_gate:
            return new_state, None
        return self._apply_gate(new_state, grid_s)

    def transport_displacements(self, layer: int, level: int, v: torch.Tensor):
        """Departure displacements (km) of a transport block, for diagnostics."""
        return self.eq_transport[layer][str(level)].displacement_km(v)
