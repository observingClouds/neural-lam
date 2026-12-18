# Standard library
from typing import Any, Dict, Union

# Third-party
import numpy as np
import torch
from torch import nn

# Local
from .. import directional, utils
from ..config import NeuralLAMConfig
from ..datastore import BaseDatastore
from ..graph_data import GraphSizes
from ..interaction_net import InteractionNet
from ..warp import DisplacementEstimator, GridRaster, band_states
from .ar_model import ARModel

# Scale of the displacement input channels (km per step)
ADVECT_DISP_SCALE_KM = 5.0


class BaseGraphModel(ARModel):
    """
    Base (abstract) class for graph-based models building on
    the encode-process-decode idea.
    """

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
        )

        self.graph_sizes = graph_sizes
        self.hierarchical = graph_sizes.hierarchical
        self.current_graph: Union[dict[str, Any], None] = None

        # Specify dimensions of data
        utils.rank_zero_print(
            f"Loaded graph with {self.num_total_grid_nodes + self.num_mesh_nodes} "
            f"nodes ({self.num_total_grid_nodes} grid, {self.num_mesh_nodes} mesh)"
        )

        # Advect-then-correct: the grid input also holds the warped state
        # W(X_t) and the displacement, and the network predicts the residual
        # to W(X_t)
        self.advect = getattr(args, "advect", "none")
        if self.advect != "none":
            if not self.boundary_forced:
                raise ValueError("--advect needs a boundary datastore")
            state_names = datastore.get_vars_names(category="state")
            unknown = set(args.advect_vars) - set(state_names)
            if unknown:
                raise ValueError(
                    f"--advect_vars {sorted(unknown)} are not state variables"
                )
            self.advect_channels = [
                state_names.index(v) for v in args.advect_vars
            ]
            self.interior_dim += len(state_names) + 2
        # (GridRaster, DisplacementEstimator) per domain and device
        self._advect_tools = {}

        # Directional edge features: the edges' projections on the
        # displacement (--advect or --synthetic_shift), embedded and added to
        # the edge representations of all edge sets
        self.directional = bool(getattr(args, "directional", False))
        if self.directional and (
            self.advect == "none"
            and getattr(args, "synthetic_shift", None) is None
        ):
            raise ValueError(
                "--directional needs a displacement: --advect or "
                "--synthetic_shift"
            )
        self._directional_geometry_cache = {}
        self._dir_feats = None

        # Determine grid hidden dim
        if args.hidden_dim_grid is None:
            # Same as hidden_dim
            hidden_dim_grid = args.hidden_dim
        else:
            hidden_dim_grid = args.hidden_dim_grid

        # interior_dim from data + static
        g2m_dim = graph_sizes.g2m_dim
        m2g_dim = graph_sizes.m2g_dim

        # Define sub-models
        # Feature embedders for interior
        self.mlp_blueprint_end = [args.hidden_dim] * (args.hidden_layers + 1)
        # For grid hidden dim
        self.grid_mlp_blueprint_end = [hidden_dim_grid] * (
            args.hidden_layers + 1
        )
        self.interior_embedder = utils.make_mlp(
            [self.interior_dim] + self.grid_mlp_blueprint_end
        )

        if self.boundary_forced:
            # Define embedder for boundary nodes
            # Optional separate embedder for boundary nodes
            if args.shared_grid_embedder:
                assert self.interior_dim == self.boundary_dim, (
                    "Grid and boundary input dimension must "
                    "be the same when using "
                    f"the same embedder, got interior_dim={self.interior_dim}, "
                    f"boundary_dim={self.boundary_dim}"
                )
                self.boundary_embedder = self.interior_embedder
            else:
                self.boundary_embedder = utils.make_mlp(
                    [self.boundary_dim] + self.grid_mlp_blueprint_end
                )

        # Projections between grid dim and hidden dim before and after processor
        self.pre_mesh_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim_grid, args.hidden_dim)
        )
        self.post_mesh_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(args.hidden_dim, hidden_dim_grid)
        )

        self.g2m_embedder = utils.make_mlp(
            [g2m_dim] + self.grid_mlp_blueprint_end
        )
        self.m2g_embedder = utils.make_mlp(
            [m2g_dim] + self.grid_mlp_blueprint_end
        )
        if self.directional:
            n_dir = directional.NUM_DIRECTIONAL_FEATURES
            self.g2m_dir_embedder = utils.make_mlp(
                [n_dir] + self.grid_mlp_blueprint_end
            )
            self.m2g_dir_embedder = utils.make_mlp(
                [n_dir] + self.grid_mlp_blueprint_end
            )

        # GNNs
        # encoder
        self.g2m_gnn = InteractionNet(
            hidden_dim_grid,
            hidden_layers=args.hidden_layers,
            update_edges=False,
            num_rec=self.num_grid_connected_mesh_nodes,
        )
        self.encoding_grid_mlp = utils.make_mlp(
            [hidden_dim_grid] + self.grid_mlp_blueprint_end
        )

        # decoder
        self.m2g_gnn = InteractionNet(
            hidden_dim_grid,
            hidden_layers=args.hidden_layers,
            update_edges=False,
            num_rec=self.num_interior_nodes,
        )

        # Output mapping (hidden_dim -> output_dim)
        self.output_map = utils.make_mlp(
            [hidden_dim_grid]
            + [hidden_dim_grid] * args.hidden_layers
            + [self.grid_output_dim],
            layer_norm=False,
        )  # No layer norm on this one

        # Compute constants for use in time_delta encoding
        if self.boundary_forced:
            step_length_ratio = (
                datastore_boundary.step_length / datastore.step_length
            )
            min_time_delta = (
                -(args.num_past_boundary_steps + 1) * step_length_ratio
            )
            max_time_delta = args.num_future_boundary_steps * step_length_ratio
            time_delta_magnitude = max(max_time_delta, abs(min_time_delta))
            freq_indices = 1.0 + torch.arange(
                self.time_delta_enc_dim // 2,
                dtype=torch.float,
            )
            self.register_buffer(
                "enc_freq_denom",
                (2 * time_delta_magnitude)
                ** (2 * freq_indices / self.time_delta_enc_dim),
                persistent=False,
            )

        # Compute indices and define clamping functions
        self.prepare_clamping_params(config, datastore)

        # Identify gated features and define gate projection
        gated_feature_names = config.training.output_clamping.gated_features
        state_feature_names = datastore.get_vars_names(category="state")
        gated_indices = [
            state_feature_names.index(name)
            for name in gated_feature_names
            if name in state_feature_names
        ]
        self.register_buffer(
            "gated_indices",
            torch.tensor(gated_indices, dtype=torch.long),
            persistent=False,
        )

        manual_thresholds_dict = (
            config.training.output_clamping.gate_thresholds
        )
        gate_thresholds = []
        for idx in gated_indices:
            name = state_feature_names[idx]
            if name in manual_thresholds_dict:
                phys_threshold = manual_thresholds_dict[name]
                standardized_threshold = (
                    phys_threshold - self.state_mean[idx]
                ) / self.state_std[idx]
                gate_thresholds.append(standardized_threshold)
            else:
                # Default is physical zero
                gate_thresholds.append(
                    -self.state_mean[idx] / self.state_std[idx]
                )

        self.register_buffer(
            "gate_thresholds",
            torch.tensor(gate_thresholds, dtype=torch.float32),
            persistent=False,
        )

        if len(gated_indices) > 0:
            self.gate_map = utils.make_mlp(
                [hidden_dim_grid]
                + [hidden_dim_grid] * args.hidden_layers
                + [len(gated_indices)],
                layer_norm=False,
            )
        else:
            self.gate_map = None

    @property
    def num_mesh_nodes(self):
        """
        Get the total number of mesh nodes in the used mesh graph
        """
        raise NotImplementedError("num_mesh_nodes not implemented")

    def set_graph(self, graph: Dict[str, Any]):
        """
        Store graph tensors for the current batch on the correct device.
        """
        device = self.interior_static_features.device

        def move_to_device(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=device)
            if isinstance(value, list):
                return [move_to_device(v) for v in value]
            return value

        self.current_graph = {
            key: move_to_device(val)
            for key, val in graph.items()
            if key
            not in [
                "hierarchical",
                "boundary_static_features",
                "interior_static_features",
                "interior_lonlat",
                "boundary_lonlat",
                "mesh_lonlat",
            ]
        }
        self.current_graph["hierarchical"] = graph["hierarchical"]
        if self.current_graph["hierarchical"] != self.hierarchical:
            raise ValueError(
                "Graph hierarchy level changed between batches, "
                "which is not supported."
            )

        # Set boundary_static_features for multi-domain support
        if "boundary_static_features" in graph:
            self.current_boundary_static_features = graph["boundary_static_features"].to(device)
        else:
            self.current_boundary_static_features = None
        # Same for the static features of the interior (domain-specific when
        # training on several domains)
        if "interior_static_features" in graph:
            self.current_interior_static_features = graph[
                "interior_static_features"
            ].to(device)
        else:
            self.current_interior_static_features = None
        self.current_interior_lonlat = graph.get("interior_lonlat")
        self.current_boundary_lonlat = graph.get("boundary_lonlat")
        self.current_mesh_lonlat = graph.get("mesh_lonlat")

    def _directional_geometry(self, device):
        """Edge vectors of the current graph (neural_lam.directional)."""
        lonlat_i = self.current_interior_lonlat
        lonlat_b = self.current_boundary_lonlat
        lonlat_m = self.current_mesh_lonlat
        if lonlat_i is None or lonlat_m is None:
            raise RuntimeError(
                "--directional needs interior_lonlat and mesh_lonlat in the "
                "graph payload (WeatherDatasetWithGraph)"
            )
        key = (
            str(device),
            lonlat_i.shape[0],
            0 if lonlat_b is None else lonlat_b.shape[0],
            tuple(m.shape[0] for m in lonlat_m),
            float(lonlat_i[0, 0]),
        )
        if key not in self._directional_geometry_cache:
            grid_xy, mesh_xy = directional.node_positions_km(
                lonlat_i.cpu().numpy(),
                None if lonlat_b is None else lonlat_b.cpu().numpy(),
                [m.cpu().numpy() for m in lonlat_m],
            )
            self._directional_geometry_cache[key] = directional.geometry(
                grid_xy.to(device),
                [x.to(device) for x in mesh_xy],
                lonlat_i.shape[0],
                self.current_graph,
                self.hierarchical,
            )
        return self._directional_geometry_cache[key]

    def directional_features(self, prev_state, forcing, disp):
        """
        Directional edge features of all edge sets (neural_lam.directional),
        from the displacement: the --advect displacement, or the
        --synthetic_shift displacement in the last two forcing channels.
        """
        if disp is None:
            disp = forcing[..., -2:].float() * ADVECT_DISP_SCALE_KM
        geo = self._directional_geometry(prev_state.device)
        with torch.autocast(prev_state.device.type, enabled=False):
            return directional.edge_features(
                disp.float(), geo, self.current_graph, self.hierarchical
            )

    def _advection_tools(self, device):
        """GridRaster and DisplacementEstimator of the current domain."""
        lonlat_i = self.current_interior_lonlat
        lonlat_b = self.current_boundary_lonlat
        if lonlat_i is None or lonlat_b is None:
            raise RuntimeError(
                "--advect needs interior_lonlat and boundary_lonlat in the "
                "graph payload (WeatherDatasetWithGraph)"
            )
        key = (
            str(device),
            lonlat_i.shape[0],
            lonlat_b.shape[0],
            float(lonlat_i[0, 0]),
            float(lonlat_b[-1, 1]),
        )
        if key not in self._advect_tools:
            lonlat = torch.cat([lonlat_i, lonlat_b]).cpu().double().numpy()
            raster = GridRaster(lonlat, lonlat_i.shape[0]).to(device)
            self._advect_tools[key] = (
                raster,
                DisplacementEstimator(raster).to(device),
            )
        return self._advect_tools[key]

    def _band_states(self, boundary_forcing):
        """Band state at t-1 and t, (B, num_boundary_nodes, d_f) each."""
        graph = self.current_graph
        if "advect_bnd_cols" not in graph:
            raise RuntimeError(
                "--advect needs the band state at t-1 and t in the boundary "
                "forcing (num_past_boundary_steps >= 2, boundary at the "
                "interior step length)"
            )
        return band_states(
            boundary_forcing,
            graph["advect_bnd_cols"],
            graph["advect_bnd_scale"],
            graph["advect_bnd_offset"],
        )

    def estimate_displacement(
        self, prev_prev_state, prev_state, boundary_forcing
    ):
        """
        Displacement per step (B, num_interior_nodes, 2) km from X_{t-1} and
        X_t over interior + band, without gradient (neural_lam.warp).
        boundary_forcing: the step's windowed boundary forcing, before the
        time-delta encoding.
        """
        raster, estimator = self._advection_tools(prev_state.device)
        band_prev, band_cur = self._band_states(boundary_forcing)
        with torch.autocast(prev_state.device.type, enabled=False):
            return estimator(
                torch.cat([prev_prev_state.float(), band_prev], dim=1),
                torch.cat([prev_state.float(), band_cur], dim=1),
                channels=self.advect_channels,
            )

    def rollout_displacement(self, init_states, boundary_forcing):
        """With --advect fixed: the displacement of the initial states."""
        if self.advect != "fixed":
            return None
        return self.estimate_displacement(
            init_states[:, 0], init_states[:, 1], boundary_forcing
        )

    def advect_state(
        self, prev_state, prev_prev_state, boundary_forcing, disp=None
    ):
        """
        W(X_t): X_t (interior + band at t) moved by the displacement (estimated
        from X_{t-1}, X_t if disp is None). State variables that are not
        boundary variables are not moved. Differentiable in prev_state.
        Returns (warped (B, num_interior_nodes, d_f), disp).
        """
        if disp is None:
            disp = self.estimate_displacement(
                prev_prev_state, prev_state, boundary_forcing
            )
        raster, _ = self._advection_tools(prev_state.device)
        _, band_cur = self._band_states(boundary_forcing)
        with torch.autocast(prev_state.device.type, enabled=False):
            warped = raster.warp(
                torch.cat([prev_state.float(), band_cur], dim=1), disp
            )
        have = self.current_graph["advect_bnd_cols"][:, 0] >= 0
        warped = torch.where(have, warped, prev_state.float())
        return warped.to(prev_state.dtype), disp.to(prev_state.dtype)

    def prepare_clamping_params(
        self, config: NeuralLAMConfig, datastore: BaseDatastore
    ):
        """
        Prepare parameters for clamping predicted values to valid range
        """

        # Read configs
        state_feature_names = datastore.get_vars_names(category="state")
        lower_lims = config.training.output_clamping.lower
        upper_lims = config.training.output_clamping.upper

        # Check that limits in config are for valid features
        unknown_features_lower = set(lower_lims.keys()) - set(
            state_feature_names
        )
        unknown_features_upper = set(upper_lims.keys()) - set(
            state_feature_names
        )
        if unknown_features_lower or unknown_features_upper:
            raise ValueError(
                "State feature limits were provided for unknown features: "
                f"{unknown_features_lower.union(unknown_features_upper)}"
            )

        # Constant parameters for clamping
        sigmoid_sharpness = 1
        softplus_sharpness = 1
        sigmoid_center = 0
        softplus_center = 0

        normalize_clamping_lim = (
            lambda x, feature_idx: (x - self.state_mean[feature_idx])
            / self.state_std[feature_idx]
        )

        # Check which clamping functions to use for each feature
        sigmoid_lower_upper_idx = []
        sigmoid_lower_lims = []
        sigmoid_upper_lims = []

        softplus_lower_idx = []
        softplus_lower_lims = []

        softplus_upper_idx = []
        softplus_upper_lims = []

        for feature_idx, feature in enumerate(state_feature_names):
            if feature in lower_lims and feature in upper_lims:
                assert (
                    lower_lims[feature] < upper_lims[feature]
                ), f'Invalid clamping limits for feature "{feature}",\
                     lower: {lower_lims[feature]}, larger than\
                     upper: {upper_lims[feature]}'
                sigmoid_lower_upper_idx.append(feature_idx)
                sigmoid_lower_lims.append(
                    normalize_clamping_lim(lower_lims[feature], feature_idx)
                )
                sigmoid_upper_lims.append(
                    normalize_clamping_lim(upper_lims[feature], feature_idx)
                )
            elif feature in lower_lims and feature not in upper_lims:
                softplus_lower_idx.append(feature_idx)
                softplus_lower_lims.append(
                    normalize_clamping_lim(lower_lims[feature], feature_idx)
                )
            elif feature not in lower_lims and feature in upper_lims:
                softplus_upper_idx.append(feature_idx)
                softplus_upper_lims.append(
                    normalize_clamping_lim(upper_lims[feature], feature_idx)
                )

        self.register_buffer(
            "sigmoid_lower_lims", torch.tensor(sigmoid_lower_lims)
        )
        self.register_buffer(
            "sigmoid_upper_lims", torch.tensor(sigmoid_upper_lims)
        )
        self.register_buffer(
            "softplus_lower_lims", torch.tensor(softplus_lower_lims)
        )
        self.register_buffer(
            "softplus_upper_lims", torch.tensor(softplus_upper_lims)
        )

        self.register_buffer(
            "clamp_lower_upper_idx", torch.tensor(sigmoid_lower_upper_idx)
        )
        self.register_buffer(
            "clamp_lower_idx", torch.tensor(softplus_lower_idx)
        )
        self.register_buffer(
            "clamp_upper_idx", torch.tensor(softplus_upper_idx)
        )

        # Define clamping functions
        self.clamp_lower_upper = lambda x: (
            self.sigmoid_lower_lims
            + (self.sigmoid_upper_lims - self.sigmoid_lower_lims)
            * torch.sigmoid(sigmoid_sharpness * (x - sigmoid_center))
        )
        self.clamp_lower = lambda x: (
            self.softplus_lower_lims
            + torch.nn.functional.softplus(
                x - softplus_center, beta=softplus_sharpness
            )
        )
        self.clamp_upper = lambda x: (
            self.softplus_upper_lims
            - torch.nn.functional.softplus(
                softplus_center - x, beta=softplus_sharpness
            )
        )

        self.inverse_clamp_lower_upper = lambda x: (
            sigmoid_center
            + utils.inverse_sigmoid(
                (x - self.sigmoid_lower_lims)
                / (self.sigmoid_upper_lims - self.sigmoid_lower_lims)
            )
            / sigmoid_sharpness
        )
        self.inverse_clamp_lower = lambda x: (
            utils.inverse_softplus(
                x - self.softplus_lower_lims, beta=softplus_sharpness
            )
            + softplus_center
        )
        self.inverse_clamp_upper = lambda x: (
            -utils.inverse_softplus(
                self.softplus_upper_lims - x, beta=softplus_sharpness
            )
            + softplus_center
        )

    def get_clamped_new_state(self, state_delta, prev_state):
        """
        Clamp prediction to valid range supplied in config
        Returns the clamped new state after adding delta to original state

        Instead of the new state being computed as
        $X_{t+1} = X_t + \\delta = X_t + model(\\{X_t,X_{t-1},...\\}, forcing)$
        The clamped values will be
        $f(f^{-1}(X_t) + model(\\{X_t, X_{t-1},... \\}, forcing))$
        Which means the model will learn to output values in the range of the
        inverse clamping function

        state_delta: (B, num_grid_nodes, feature_dim)
        prev_state: (B, num_grid_nodes, feature_dim)
        """

        # Assign new state, but overwrite clamped values of each type later
        new_state = prev_state + state_delta

        # Sigmoid/logistic clamps between ]a,b[
        if self.clamp_lower_upper_idx.numel() > 0:
            idx = self.clamp_lower_upper_idx

            new_state[:, :, idx] = self.clamp_lower_upper(
                self.inverse_clamp_lower_upper(prev_state[:, :, idx])
                + state_delta[:, :, idx]
            )

        # Softplus clamps between ]a,infty[
        if self.clamp_lower_idx.numel() > 0:
            idx = self.clamp_lower_idx

            new_state[:, :, idx] = self.clamp_lower(
                self.inverse_clamp_lower(prev_state[:, :, idx])
                + state_delta[:, :, idx]
            )

        # Softplus clamps between ]-infty,b[
        if self.clamp_upper_idx.numel() > 0:
            idx = self.clamp_upper_idx

            new_state[:, :, idx] = self.clamp_upper(
                self.inverse_clamp_upper(prev_state[:, :, idx])
                + state_delta[:, :, idx]
            )

        return new_state

    @property
    def num_grid_connected_mesh_nodes(self):
        """
        Get the total number of mesh nodes that have a connection to
        the grid (e.g. bottom level in a hierarchy)
        """
        raise NotImplementedError(
            "num_grid_connected_mesh_nodes not implemented"
        )

    def embedd_mesh_nodes(self):
        """
        Embed static mesh features
        Returns tensor of shape (num_mesh_nodes, d_h)
        """
        raise NotImplementedError("embedd_mesh_nodes not implemented")

    def process_step(self, mesh_rep):
        """
        Process step of embedd-process-decode framework
        Processes the representation on the mesh, possible in multiple steps

        mesh_rep: has shape (B, num_mesh_nodes, d_h)
        Returns mesh_rep: (B, num_mesh_nodes, d_h)
        """
        raise NotImplementedError("process_step not implemented")

    def predict_step(
        self, prev_state, prev_prev_state, forcing, boundary_forcing, disp=None
    ):
        """
        Step state one step ahead using prediction model, X_{t-1}, X_t -> X_t+1
        prev_state: (B, num_interior_nodes, feature_dim), X_t
        prev_prev_state: (B, num_interior_nodes, feature_dim), X_{t-1}
        forcing: (B, num_interior_nodes, forcing_dim)
        boundary_forcing: (B, num_boundary_nodes, boundary_forcing_dim)
        disp: (B, num_interior_nodes, 2) km, displacement for --advect fixed
            (estimated here if None)

        With --advect, X_{t+1} = W(X_t) + delta, with W(X_t) X_t moved by the
        displacement, and W(X_t) and the displacement are grid inputs.
        """
        if self.current_graph is None:
            raise RuntimeError(
                "Graph data has not been set for the current batch. "
                "Ensure the dataloader provides graph information via "
                "WeatherDatasetWithGraph."
            )
        batch_size = prev_state.shape[0]
        graph = self.current_graph

        # Use per-domain static features if available, else model's
        current_interior_static = (
            self.current_interior_static_features
            if getattr(self, "current_interior_static_features", None)
            is not None
            else self.interior_static_features
        )

        # Advect-then-correct: residual to the warped state
        if self.advect != "none":
            base_state, disp = self.advect_state(
                prev_state, prev_prev_state, boundary_forcing, disp
            )
            advect_features = (base_state, disp / ADVECT_DISP_SCALE_KM)
        else:
            base_state = prev_state
            advect_features = ()

        # Directional edge features, used by the edge embeddings below and in
        # process_step
        self._dir_feats = (
            self.directional_features(
                prev_state, forcing, disp if self.advect != "none" else None
            )
            if self.directional
            else None
        )

        # Create full interior node features of shape
        # (B, num_interior_nodes, interior_dim)
        interior_features = torch.cat(
            (
                prev_state,
                prev_prev_state,
                forcing,
                *advect_features,
                self.expand_to_batch(current_interior_static, batch_size),
            ),
            dim=-1,
        )

        if self.boundary_forced:
            # sin-encode time deltas for boundary forcing
            boundary_forcing = self.encode_forcing_time_deltas(boundary_forcing)

            # Use per-domain static features if available, else model's
            current_boundary_static = (
                self.current_boundary_static_features
                if self.current_boundary_static_features is not None
                else self.boundary_static_features
            )

            # Create full boundary node features of shape
            # (B, num_boundary_nodes, boundary_dim)
            boundary_features = torch.cat(
                (
                    boundary_forcing,
                    self.expand_to_batch(
                        current_boundary_static,
                        batch_size
                    ),
                ),
                dim=-1,
            )

            # Embed boundary features
            boundary_emb = self.boundary_embedder(boundary_features)
            # (B, num_boundary_nodes, d_h)

        # Embed all features
        interior_emb = self.interior_embedder(
            interior_features
        )  # (B, num_interior_nodes, d_h)
        g2m_emb = self.g2m_embedder(graph["g2m_features"])  # (M_g2m, d_h)
        m2g_emb = self.m2g_embedder(graph["m2g_features"])  # (M_m2g, d_h)
        mesh_emb = self.embedd_mesh_nodes()

        if self.boundary_forced:
            # Merge interior and boundary emb into input embedding
            # We enforce ordering (interior, boundary) of nodes
            full_grid_emb = torch.cat((interior_emb, boundary_emb), dim=1)
        else:
            # Only maps from interior to mesh
            full_grid_emb = interior_emb

        # Map from grid to mesh
        mesh_emb_expanded = self.expand_to_batch(
            mesh_emb, batch_size
        )  # (B, num_mesh_nodes, d_h)
        g2m_emb_expanded = self.expand_to_batch(g2m_emb, batch_size)
        if self.directional:
            g2m_emb_expanded = g2m_emb_expanded + self.g2m_dir_embedder(
                self._dir_feats["g2m"]
            )

        # Encode to mesh
        mesh_rep = self.g2m_gnn(
            full_grid_emb,
            mesh_emb_expanded,
            g2m_emb_expanded,
            graph["g2m_edge_index"],
        )  # (B, num_mesh_nodes, d_h)
        # Also MLP with residual for grid representation
        grid_rep = interior_emb + self.encoding_grid_mlp(
            interior_emb
        )  # (B, num_interior_nodes, d_h)

        # Project up mesh rep to hidden dim of graph
        mesh_rep = self.pre_mesh_proj(mesh_rep)

        # Run processor step
        mesh_rep = self.process_step(mesh_rep)

        # Project down mesh rep to hidden dim of grid
        mesh_rep = self.post_mesh_proj(mesh_rep)

        # Map back from mesh to grid
        m2g_emb_expanded = self.expand_to_batch(m2g_emb, batch_size)
        if self.directional:
            m2g_emb_expanded = m2g_emb_expanded + self.m2g_dir_embedder(
                self._dir_feats["m2g"]
            )
        grid_rep = self.m2g_gnn(
            mesh_rep,
            grid_rep,
            m2g_emb_expanded,
            graph["m2g_edge_index"],
        )  # (B, num_interior_nodes, d_h)

        # Map to output dimension, only for grid
        net_output = self.output_map(
            grid_rep
        )  # (B, num_interior_nodes, d_grid_out)

        if self.output_std:
            pred_delta_mean, pred_std_raw = net_output.chunk(
                2, dim=-1
            )  # both (B, num_interior_nodes, d_f)
            # NOTE: The predicted std. is not scaled in any way here
            # linter for some reason does not think softplus is callable
            # pylint: disable-next=not-callable
            pred_std = torch.nn.functional.softplus(pred_std_raw)
        elif self.num_quantiles > 0:
            # Net output is (B, num_interior_nodes, num_quantiles * d_f)
            # Treat the net_output as (B, num_interior_nodes, d_f, n_q)
            pred_quantiles = net_output.view(
                batch_size, -1, self.num_quantiles
            )  # (B*N, d_f, n_q)
            pred_quantiles = pred_quantiles.view(
                batch_size, -1, pred_quantiles.shape[1], self.num_quantiles
            )  # (B, N, d_f, n_q)

            # Use median as point prediction
            mid_idx = self.num_quantiles // 2
            if self.num_quantiles % 2 == 1:
                pred_delta_mean = pred_quantiles[:, :, :, mid_idx]
            else:
                pred_delta_mean = (
                    pred_quantiles[:, :, :, mid_idx - 1]
                    + pred_quantiles[:, :, :, mid_idx]
                ) / 2
            pred_std = pred_quantiles  # (B, N, d_f, n_q)
        else:
            pred_delta_mean = net_output
            pred_std = None

        # Rescale with one-step difference statistics
        rescaled_delta_mean = pred_delta_mean * self.diff_std + self.diff_mean

        if self.gate_map is not None:
            # Predict gate logits
            gate_logits = self.gate_map(grid_rep)  # (B, N, num_gated)
            gate_probs = torch.sigmoid(gate_logits)

            # Apply gate to rescaled deltas
            # Note: rescaled_delta_mean is (B, N, d_f)
            # gate_probs is (B, N, num_gated)
            # Thresholding logic: (1-gate)*threshold + gate*intensity
            # This ensures that when gate is 0, we predict the threshold.
            rescaled_delta_mean[:, :, self.gated_indices] = (
                (1.0 - gate_probs) * self.gate_thresholds
                + gate_probs * rescaled_delta_mean[:, :, self.gated_indices]
            )

            # We also need to return the gate probabilities (or logits) for loss
            # But predict_step only returns (new_state, pred_std)
            # We can pack gate_probs into pred_std if it's otherwise None,
            # but pred_std is used for uncertainty.
            # A better way might be to attach it to the model or return it.
            # Given ARModel.unroll_prediction, we should probably return it.
            # Let's see how unroll_prediction handles pred_std.
            gate_info = gate_logits
        else:
            gate_info = None

        # Clamp values to valid range (also add the delta to the previous state)
        new_state = self.get_clamped_new_state(rescaled_delta_mean, base_state)

        if gate_info is not None:
            if pred_std is None:
                pred_std = gate_info
            elif isinstance(pred_std, torch.Tensor):
                # Check if it has the same shape as gate_info (except last dim)
                # This is a bit hacky, but we need to return both.
                # If pred_std is (B, N, d_f), and gate_info is (B, N, num_gated)
                # we could concatenate them or return a tuple/dict.
                # But unroll_prediction expects a tensor that it can stack.
                # Actually, unroll_prediction in ARModel stacks them:
                # pred_std_list.append(step_pred_std)
                # return ..., torch.stack(pred_std_list, dim=1)
                # So it MUST be a tensor.

                if pred_std.dim() == 4:  # (B, N, d_f, n_q)
                    # For quantiles, gate_info (B, N, num_gated) needs to be
                    # expanded to (B, N, num_gated, n_q) or similar
                    # BCE loss in ARModel expects (..., num_gated).
                    # We can't easily concatenate across different dimensions.
                    # For now, we append it as a new "quantile-like" dimension
                    # but only if n_q=1 or we just expand it.
                    # To keep it simple and compatible with ARModel extraction:
                    # we expand gate_info to (B, N, num_gated, 1) and pad with
                    # zeros to match n_q, then concatenate on d_f dim? No.
                    
                    # Better: concatenate on d_f dimension, with n_q = 1 for gate
                    # but we need n_q to match.
                    gate_info_unsqueezed = gate_info.unsqueeze(-1) # (B, N, num_gated, 1)
                    gate_info_expanded = gate_info_unsqueezed.expand(
                        -1, -1, -1, self.num_quantiles
                    )
                    pred_std = torch.cat([pred_std, gate_info_expanded], dim=-2)
                else:
                    # If we have both, we concatenate them along the last dimension.
                    # We'll need to handle this in training_step.
                    pred_std = torch.cat([pred_std, gate_info], dim=-1)

        return new_state, pred_std

    def encode_forcing_time_deltas(self, boundary_forcing):
        """
        Build sinusoidal encodings of time deltas in boundary forcing. Removes
        original time delta features and replaces these with encoded sinusoidal
        features, returning the full new forcing tensor.

        Parameters
        ----------
        boundary_forcing : torch.Tensor
            Tensor of shape (B, num_nodes, num_forcing_dims) containing boundary
            forcing features. Time delta features are the last
            self.boundary_time_delta_dims dimensions of the num_forcing_dims
            feature dimensions.


        Returns
        -------
        encoded_forcing : torch.Tensor
            Tensor of shape (B, num_nodes, num_forcing_dims'), where the
            time delta features have been removed and encoded versions added.
            Note that this might change the number of feature dimensions.
        """
        # Extract time delta dimensions
        time_deltas = boundary_forcing[..., -self.boundary_time_delta_dims :]
        # (B, num_boundary_nodes, num_time_deltas)

        # Compute sinusoidal encodings
        frequencies = time_deltas.unsqueeze(-1) / self.enc_freq_denom
        # (B, num_boundary_nodes, num_time_deltas, num_freq)
        encodings_stacked = torch.cat(
            (
                torch.sin(frequencies),
                torch.cos(frequencies),
            ),
            dim=-1,
        )
        # (B, num_boundary_nodes, num_time_deltas, 2*num_freq)

        encoded_time_deltas = encodings_stacked.flatten(-2, -1)
        # (B, num_boundary_nodes, num_encoding_dims)

        # Put together encoded time deltas with rest of boundary_forcing
        return torch.cat(
            (
                boundary_forcing[..., : -self.boundary_time_delta_dims],
                encoded_time_deltas,
            ),
            dim=-1,
        )
