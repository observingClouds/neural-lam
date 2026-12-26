"""
SO(2)-equivariant message passing with scalar and vector channels.

Every node carries invariant scalars ``s`` (..., C) and horizontal vectors ``v``
(..., Cv, 2), with components (east, north) in the local tangent plane of the graph
projection. All layers here commute with a rotation of the horizontal plane: rotating
every input vector (edge vectors, wind, displacement) by the same angle rotates every
output vector by that angle and leaves every scalar unchanged. Reflections are not
symmetries (cross products and 90-degree turns are used), which matches the Coriolis
force.

Vectors are handled as complex numbers (x + iy) stored as real pairs, so that bf16
autocast works:

* ``cmul``/``cconj``: complex product and conjugate,
* ``CLinear``: complex linear map over channels (rotation and scaling per pair of
  channels), equivariant because a complex weight commutes with the rotation e^{ia},
* invariants: ``a * conj(b)`` for two vectors (dot and cross product), ``|a|^2``.

Two layers:

* ``EquiInteractionNet``: the interaction network of neural-lam with vector channels.
  The message MLP sees the vectors of both nodes rotated into the frame of the edge
  (``v * conj(e_hat)``, invariant), so it can use any function of the geometry; its
  vector output is rotated back with ``e_hat``. Zero-length edges (up/down edges
  between coincident nodes) have no frame and pass vectors through a gated
  ``CLinear`` path, which every edge also has.
* ``TransportBlock``: semi-Lagrangian aggregation on one mesh level. Each node reads
  K displacements ``D_k`` from its vector channels and averages its neighbours (within
  a radius) with Gaussian weights centred at the departure point ``x_i - D_k``:
  ``w_ij ~ exp(-|e_ij - D_k|^2 / 2 sigma_k^2)``, ``e_ij = x_i - x_j``. This is a
  learnable interpolation at a learned departure point, directly on the mesh, without
  a raster; it is equivariant because the weights depend only on ``|e - D|``.
"""

# Standard library
import math
from typing import Dict, Tuple

# Third-party
import numpy as np
import torch
import torch_geometric as pyg
from torch import nn

# Local
from . import utils


def cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex product of (..., 2) real pairs."""
    return torch.stack(
        (
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0],
        ),
        dim=-1,
    )


def cconj(a: torch.Tensor) -> torch.Tensor:
    """Complex conjugate of (..., 2) real pairs."""
    return torch.stack((a[..., 0], -a[..., 1]), dim=-1)


def pair_invariants(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a * conj(b) per channel, flattened: (..., C, 2) x2 -> (..., 2C) invariants
    (dot and cross product)."""
    return cmul(a, cconj(b)).flatten(-2)


def sq_norm(a: torch.Tensor) -> torch.Tensor:
    """|a|^2 per channel: (..., C, 2) -> (..., C)."""
    return a.pow(2).sum(-1)


def scatter_sum(
    src: torch.Tensor, index: torch.Tensor, num: int, dim: int = 1
) -> torch.Tensor:
    """Sum src over index along dim into num slots."""
    shape = list(src.shape)
    shape[dim] = num
    out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    return out.index_add_(dim, index, src)


class CLinear(nn.Module):
    """Complex linear map over channels, no bias: (..., cin, 2) -> (..., cout, 2)."""

    def __init__(self, cin: int, cout: int, zero_init: bool = False):
        super().__init__()
        self.re = nn.Linear(cin, cout, bias=False)
        self.im = nn.Linear(cin, cout, bias=False)
        if zero_init:
            nn.init.zeros_(self.re.weight)
            nn.init.zeros_(self.im.weight)
        else:
            std = 1.0 / math.sqrt(2 * cin)
            nn.init.normal_(self.re.weight, std=std)
            nn.init.normal_(self.im.weight, std=std)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        x, y = v[..., 0], v[..., 1]
        return torch.stack(
            (self.re(x) - self.im(y), self.re(y) + self.im(x)), dim=-1
        )


class VectorNorm(nn.Module):
    """Scale vectors by the rms norm over channels, with a learned gain per channel
    (equivariant counterpart of LayerNorm)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(sq_norm(v).mean(-1, keepdim=True) + self.eps)
        return v / rms[..., None] * self.gain[:, None]


def edge_frame(vec_km: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unit edge vectors (E, 2); zero for zero-length edges."""
    length = vec_km.norm(dim=-1, keepdim=True)
    return torch.where(length > eps, vec_km / length.clamp_min(eps), 0.0)


def _local_index(edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sender and receiver indices relative to their own node sets (as in
    InteractionNet)."""
    send = edge_index[0] - edge_index[0].min()
    rec = edge_index[1] - edge_index[1].min()
    return send, rec


class EquiInteractionNet(nn.Module):
    """
    Interaction network on (scalar, vector) node states.

    Message j -> i (e_hat: unit vector of the edge, receiver minus sender):
        invariants = [edge, s_j, s_i, v_j conj(e_hat), v_i conj(e_hat),
                      v_i conj(v_j), |v_j|^2, |v_i|^2]
        m_s = MLP(invariants)
        m_v = (A(m_s) as complex) * e_hat + sigmoid(g(m_s)) * CLinear(v_j)
    Update of receiver i, with M_s, M_v the sums over incoming messages:
        s_i += MLP([s_i, M_s, v_i conj(M_v), |M_v|^2])
        v_i += sigmoid(h(ds)) * VectorNorm(CLinear(M_v))
    The edge scalars are updated with m_s (residual), as in InteractionNet.

    vector_mode "interp" (for the decoder): vector messages are a convex
    combination of the sender vectors, m_v = w_ij * CLinear(v_j) with
    w_ij = softmax over the incoming edges of i of a learned logit per channel,
    and v_i += CLinear(M_v) (no edge-frame term, no gate, no VectorNorm). A
    uniform sender field then gives a uniform M_v: the receiver vectors are an
    interpolation of the sender vectors and carry no imprint of the sender
    lattice.

    vector_mode "gauss" (for the decoder): as "interp", but with fixed weights
    passed to forward as vec_weight (E,), e.g. a normalised Gaussian of the edge
    length. Learned softmax weights stay sharp and leave an imprint of the
    sender lattice where the set of senders changes from one receiver to the
    next; a fixed smooth kernel that is small at the edge of the stencil does not.
    """

    def __init__(
        self,
        dim: int,
        vdim: int,
        hidden_layers: int = 1,
        update_edges: bool = True,
        num_rec: int = None,
        vector_mode: str = "full",
    ):
        super().__init__()
        if vector_mode not in ("full", "interp", "gauss"):
            raise ValueError(f"unknown vector_mode {vector_mode}")
        self.vector_mode = vector_mode
        self.vdim = vdim
        self.update_edges = update_edges
        self.num_rec = num_rec
        edge_in = 3 * dim + 8 * vdim
        self.edge_mlp = utils.make_mlp([edge_in] + [dim] * (hidden_layers + 1))
        self.send_vec = CLinear(vdim, vdim)
        node_in = 2 * dim + 3 * vdim
        self.node_mlp = utils.make_mlp([node_in] + [dim] * (hidden_layers + 1))
        self.node_vec = CLinear(vdim, vdim)
        if vector_mode == "full":
            self.edge_vec = nn.Linear(dim, 3 * vdim)
            self.node_gate = nn.Linear(dim, vdim)
            self.vnorm = VectorNorm(vdim)
        elif vector_mode == "interp":
            self.edge_logit = nn.Linear(dim, vdim)

    def forward(self, send, rec, edge_rep, edge_index, e_hat, vec_weight=None):
        """
        send, rec: (s (B, N, C), v (B, N, Cv, 2)) of sender and receiver nodes
        edge_rep: (B, E, C) edge scalars
        edge_index: (2, E), row 0 sender, row 1 receiver
        e_hat: (E, 2) unit edge vectors (receiver minus sender), zero if undefined
        vec_weight: (E,) fixed vector weights, summing to 1 per receiver
            (vector_mode "gauss" only)
        """
        s_send, v_send = send
        s_rec, v_rec = rec
        send_idx, rec_idx = _local_index(edge_index)
        num_rec = (
            self.num_rec if self.num_rec is not None else s_rec.shape[1]
        )

        s_j, v_j = s_send[:, send_idx], v_send[:, send_idx]
        s_i, v_i = s_rec[:, rec_idx], v_rec[:, rec_idx]
        e = e_hat.to(v_j.dtype)[None, :, None, :]  # (1, E, 1, 2)
        e_conj = cconj(e)
        inv = torch.cat(
            (
                edge_rep,
                s_j,
                s_i,
                cmul(v_j, e_conj).flatten(-2),
                cmul(v_i, e_conj).flatten(-2),
                pair_invariants(v_i, v_j),
                sq_norm(v_j),
                sq_norm(v_i),
            ),
            dim=-1,
        )
        m_s = self.edge_mlp(inv)  # (B, E, C)
        if self.vector_mode == "full":
            a = self.edge_vec(m_s)
            a_frame = a[..., : 2 * self.vdim].unflatten(-1, (self.vdim, 2))
            gate = torch.sigmoid(a[..., 2 * self.vdim :])
            m_v = cmul(a_frame, e) + gate[..., None] * self.send_vec(v_j)
        elif self.vector_mode == "gauss":
            if vec_weight is None:
                raise ValueError("vector_mode gauss needs vec_weight")
            m_v = vec_weight.to(v_j.dtype)[None, :, None, None] * self.send_vec(v_j)
        else:
            with torch.autocast(device_type=m_s.device.type, enabled=False):
                logit = self.edge_logit(m_s.float())  # (B, E, Cv)
                w = pyg.utils.softmax(
                    logit.permute(1, 0, 2), rec_idx, num_nodes=num_rec, dim=0
                ).permute(1, 0, 2)
            m_v = w[..., None].to(v_j.dtype) * self.send_vec(v_j)

        agg_s = scatter_sum(m_s, rec_idx, num_rec)
        agg_v = scatter_sum(m_v, rec_idx, num_rec)
        ds = self.node_mlp(
            torch.cat(
                (s_rec, agg_s, pair_invariants(v_rec, agg_v), sq_norm(agg_v)),
                dim=-1,
            )
        )
        if self.vector_mode == "full":
            dv = torch.sigmoid(self.node_gate(ds))[..., None] * self.vnorm(
                self.node_vec(agg_v)
            )
        else:
            dv = self.node_vec(agg_v)
        new = (s_rec + ds, v_rec + dv)
        if self.update_edges:
            return new, edge_rep + m_s
        return new


def gaussian_edge_weights(length_km, edge_index, num_rec, sigma_km):
    """Weights exp(-d^2 / (2 sigma^2)) of the edges, normalised to sum to 1 over
    the incoming edges of each receiver. length_km (E,), edge_index (2, E)."""
    _, rec = _local_index(edge_index)
    w = torch.exp(-length_km.double() ** 2 / (2 * sigma_km**2))
    tot = torch.zeros(num_rec, dtype=w.dtype, device=w.device).index_add_(0, rec, w)
    return (w / tot[rec]).float()


def radius_edges(pos_km: np.ndarray, radius_km: float) -> np.ndarray:
    """All pairs (sender, receiver) within radius_km, self-loops included: (2, E)."""
    # Third-party
    from scipy.spatial import cKDTree

    tree = cKDTree(pos_km)
    pairs = tree.query_pairs(radius_km, output_type="ndarray")
    n = len(pos_km)
    loops = np.stack([np.arange(n), np.arange(n)], axis=1)
    pairs = np.concatenate([pairs, pairs[:, ::-1], loops])
    return pairs.T.copy()


class TransportBlock(nn.Module):
    """
    Semi-Lagrangian aggregation at learned departure points on one mesh level.

    Node i reads K displacements D_k = disp_scale_km * CLinear(v_i) (km per call),
    and with e_ij = x_i - x_j (km) takes per head k
        w_ijk = softmax_j(-|e_ij - D_k|^2 / (2 sigma_k^2)),
        T_s,k = sum_j w_ijk P_k(s_j),   T_v,k = sum_j w_ijk Q_k(v_j),
    over neighbours within the radius. sigma_k is learned (initialised to the node
    spacing). D starts at zero (a plain Gaussian smoother) and must be learned
    from the vector channels, which carry the displacement input.
    Update: s_i += MLP([s_i, T_s, v_i conj(T_v), |T_v|^2]),
            v_i += sigmoid(h(ds)) * VectorNorm(CLinear(T_v)).
    """

    def __init__(
        self,
        dim: int,
        vdim: int,
        heads: int,
        sigma_km: float,
        disp_scale_km: float,
        hidden_layers: int = 1,
        fixed_disp: bool = False,
    ):
        super().__init__()
        if dim % heads or vdim % heads:
            raise ValueError("dim and vdim must be divisible by the heads")
        self.heads = heads
        self.disp_scale_km = disp_scale_km
        # fixed_disp: the departure displacement is given to forward() (a test
        # of whether the block can execute a known shift), no learned D
        self.disp = None if fixed_disp else CLinear(vdim, heads, zero_init=True)
        self.log_sigma = nn.Parameter(
            torch.full((heads,), math.log(sigma_km))
        )
        self.val = nn.Linear(dim, dim)
        self.vval = CLinear(vdim, vdim)
        self.node_mlp = utils.make_mlp(
            [2 * dim + 3 * vdim] + [dim] * (hidden_layers + 1)
        )
        self.node_vec = CLinear(vdim, vdim)
        self.node_gate = nn.Linear(dim, vdim)
        self.vnorm = VectorNorm(vdim)

    def displacement_km(self, v: torch.Tensor) -> torch.Tensor:
        """(B, N, K, 2) departure displacements in km."""
        return self.disp(v) * self.disp_scale_km

    def forward(self, node, edge_index, evec_km, disp_km=None):
        """
        node: (s (B, N, C), v (B, N, Cv, 2))
        edge_index: (2, E) radius graph of this level, row 0 sender, row 1 receiver
        evec_km: (E, 2) receiver minus sender, km
        disp_km: (B, 2) or (B, N, 2) departure displacement for every node (or
            per node) and head, km; required with fixed_disp, ignored otherwise
        """
        s, v = node
        B, N, C = s.shape
        H = self.heads
        send_idx, rec_idx = edge_index[0], edge_index[1]

        with torch.autocast(device_type=s.device.type, enabled=False):
            if self.disp is None:
                if disp_km is None:
                    raise ValueError("fixed_disp transport needs disp_km")
                if disp_km.dim() == 2:
                    d_e = disp_km.float()[:, None, None, :]  # (B, 1, 1, 2)
                else:
                    d_e = disp_km.float()[:, rec_idx, None, :]  # (B, E, 1, 2)
            else:
                d_e = self.displacement_km(v.float())[:, rec_idx]  # (B, E, H, 2)
            diff = evec_km[None, :, None, :] - d_e  # (B, E, H, 2)
            sigma = self.log_sigma.exp()
            logits = -diff.pow(2).sum(-1) / (2 * sigma**2)  # (B, E, H)
            w = pyg.utils.softmax(
                logits.permute(1, 0, 2), rec_idx, num_nodes=N, dim=0
            ).permute(1, 0, 2)  # (B, E, H)

        vals = self.val(s)[:, send_idx].unflatten(-1, (H, C // H))
        t_s = scatter_sum(
            (w[..., None].to(vals.dtype) * vals).flatten(-2), rec_idx, N
        )
        vv = self.vval(v)[:, send_idx]  # (B, E, Cv, 2)
        vv = vv.unflatten(2, (H, -1)) * w[..., None, None].to(vv.dtype)
        t_v = scatter_sum(vv.flatten(2, 3), rec_idx, N)

        ds = self.node_mlp(
            torch.cat(
                (s, t_s, pair_invariants(v, t_v), sq_norm(t_v)), dim=-1
            )
        )
        dv = torch.sigmoid(self.node_gate(ds))[..., None] * self.vnorm(
            self.node_vec(t_v)
        )
        return s + ds, v + dv


def mesh_displacements(d_grid, num_interior, g2m_edge_index, mesh_sizes, up_edge_index):
    """
    Displacement (km) per mesh node from the field on the interior grid nodes,
    d_grid (B, num_interior, 2): level 0 the mean over its g2m edges from interior
    nodes, level l the mean over its up edges from level l - 1. Nodes without such
    edges take the domain mean. Returns a list of (B, N_l, 2).
    """
    fallback = d_grid.mean(dim=1, keepdim=True)

    def mean_at(values, send, rec, n):
        b, _, c = values.shape
        tot = values.new_zeros(b, n, c).index_add_(1, rec, values[:, send])
        cnt = values.new_zeros(n).index_add_(0, rec, values.new_ones(len(rec)))
        out = tot / cnt.clamp(min=1)[None, :, None]
        return torch.where(cnt[None, :, None] > 0, out, fallback)

    interior = g2m_edge_index[0] < num_interior
    send, rec = g2m_edge_index[0, interior], g2m_edge_index[1, interior]
    out = [mean_at(d_grid, send, rec, mesh_sizes[0])]
    for lvl, up in enumerate(up_edge_index, start=1):
        out.append(mean_at(out[-1], up[0], up[1], mesh_sizes[lvl]))
    return out


class TransportGraphs:
    """Radius graphs of mesh levels, built once per domain and device."""

    def __init__(self):
        self._cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, pos_m: torch.Tensor, radius_km: float, device):
        key = (
            str(device),
            pos_m.shape[0],
            float(pos_m[0, 0]),
            float(pos_m[-1, 1]),
            radius_km,
        )
        if key not in self._cache:
            pos_km = pos_m.detach().double().cpu().numpy() / 1000.0
            ei = radius_edges(pos_km, radius_km)
            evec = pos_km[ei[1]] - pos_km[ei[0]]
            self._cache[key] = (
                torch.as_tensor(ei, dtype=torch.long, device=device),
                torch.as_tensor(evec, dtype=torch.float32, device=device),
            )
        return self._cache[key]
