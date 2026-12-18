"""
Directional edge features: the projection of each edge on the displacement per step,
so that a message-passing layer can weight its messages by where they come from
relative to the motion (docs/l7d23_next_experiments.md in the experiment repository,
phase 2, "T0 with an explicit directional input").

For an edge from sender s to receiver r with edge vector e = x_r - x_s (km, east and
north in a tangent plane) and the displacement d (km per step) at the receiver:

    along  = (e . d) / |e|^2     shift along the edge, in edge lengths
    across = (e x d) / |e|^2     shift across the edge, in edge lengths
    size   = |d| / |e|

A field moved by d is f(x_r - d) at the receiver; the senders with along close to 1
(and across close to 0) hold that value. |e| has a floor of half the median edge length
of the edge set, so that edges between coincident nodes (up and down edges of a tree
mesh) have finite features. The displacement is given at the grid
nodes; on the mesh it is the mean over the incoming grid-to-mesh edges from interior
cells (level 0) and over the incoming up edges (levels >= 1).
"""

from typing import Dict, List, Sequence

import numpy as np
import torch

from .warp import tangent_plane_km

NUM_DIRECTIONAL_FEATURES = 3


def node_positions_km(
    interior_lonlat, boundary_lonlat, mesh_lonlat: Sequence
) -> tuple:
    """
    Positions in km of the grid nodes (interior, then boundary) and of the mesh nodes
    of each level, in one tangent plane. Lon/lat in degrees, longitude first.
    Returns (grid_xy (N_grid, 2), [mesh_xy (N_l, 2) per level]) as float32 tensors.
    """
    parts = [np.asarray(interior_lonlat, dtype=np.float64)]
    if boundary_lonlat is not None:
        parts.append(np.asarray(boundary_lonlat, dtype=np.float64))
    num_grid = sum(len(p) for p in parts)
    levels = [np.asarray(m, dtype=np.float64) for m in mesh_lonlat]
    xy = torch.tensor(tangent_plane_km(np.concatenate(parts + levels)), dtype=torch.float32)
    out, start = [], num_grid
    for lvl in levels:
        out.append(xy[start : start + len(lvl)])
        start += len(lvl)
    return xy[:num_grid], out


def edge_vectors(
    send_xy: torch.Tensor, rec_xy: torch.Tensor, edge_index: torch.Tensor
) -> tuple:
    """
    Edge vectors (M, 2) km, receiver minus sender, and the floor of their length
    (half the median length, at least 1 m).
    """
    e = rec_xy[edge_index[1]] - send_xy[edge_index[0]]
    return e, max(0.5 * float(e.norm(dim=-1).median()), 1e-3)


def scatter_mean(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    num_rec: int,
    fallback: torch.Tensor,
) -> torch.Tensor:
    """
    Mean of the sender values (B, N_send, C) over the incoming edges of each of the
    num_rec receivers -> (B, num_rec, C); receivers without edges take fallback
    (B, C).
    """
    b, _, c = values.shape
    send, rec = edge_index[0], edge_index[1]
    total = values.new_zeros(b, num_rec, c).index_add_(1, rec, values[:, send])
    count = values.new_zeros(num_rec).index_add_(
        0, rec, values.new_ones(rec.shape[0])
    )
    mean = total / count.clamp_min(1.0)[None, :, None]
    return torch.where(count[None, :, None] > 0, mean, fallback[:, None])


def features(edges: tuple, d_rec: torch.Tensor) -> torch.Tensor:
    """
    Directional features (B, M, 3) of edges (vectors e (M, 2), length floor) and
    receiver displacements d_rec (B, M, 2).
    """
    e, floor = edges
    len2 = (e * e).sum(-1).clamp_min(floor**2)  # (M,)
    along = (e[None] * d_rec).sum(-1) / len2
    across = (e[None, :, 0] * d_rec[..., 1] - e[None, :, 1] * d_rec[..., 0]) / len2
    size = d_rec.norm(dim=-1) / len2.sqrt()
    return torch.stack([along, across, size], -1)


def mesh_displacements(
    d_grid: torch.Tensor,
    num_interior: int,
    g2m_edge_index: torch.Tensor,
    mesh_sizes: List[int],
    up_edge_index: Sequence[torch.Tensor],
) -> List[torch.Tensor]:
    """
    Displacement at the mesh nodes of each level, [(B, N_l, 2)], from the one at the
    interior grid nodes d_grid (B, num_interior, 2): level 0 the mean over the g2m
    edges from interior cells, level l the mean over the up edges from level l-1.
    Nodes without such edges take the domain mean.
    """
    fallback = d_grid.mean(1)
    interior = g2m_edge_index[0] < num_interior
    levels = [
        scatter_mean(d_grid, g2m_edge_index[:, interior], mesh_sizes[0], fallback)
    ]
    for lvl, up in enumerate(up_edge_index, start=1):
        levels.append(scatter_mean(levels[-1], up, mesh_sizes[lvl], fallback))
    return levels


def edge_features(
    d_grid: torch.Tensor,
    geometry: Dict[str, object],
    graph: Dict[str, object],
    hierarchical: bool,
) -> Dict[str, object]:
    """
    Directional features of all edge sets of the graph, from the displacement at the
    interior grid nodes d_grid (B, num_interior, 2) km per step. geometry holds the
    edge vectors and length floors ("g2m", "m2g", "m2m", "up", "down"; lists per
    level where the graph has levels; see edge_vectors) and "num_interior" and "mesh_sizes". Returns the same keys with
    (B, M, 3) tensors.
    """
    num_interior = geometry["num_interior"]
    up_index = graph["mesh_up_edge_index"] if hierarchical else []
    d_mesh = mesh_displacements(
        d_grid, num_interior, graph["g2m_edge_index"], geometry["mesh_sizes"], up_index
    )

    def at_rec(d_nodes, edge_index):
        return d_nodes[:, edge_index[1]]

    out = {
        "g2m": features(geometry["g2m"], at_rec(d_mesh[0], graph["g2m_edge_index"])),
        "m2g": features(geometry["m2g"], at_rec(d_grid, graph["m2g_edge_index"])),
    }
    if hierarchical:
        out["m2m"] = [
            features(e, at_rec(d_mesh[lvl], idx))
            for lvl, (e, idx) in enumerate(zip(geometry["m2m"], graph["m2m_edge_index"]))
        ]
        out["up"] = [
            features(e, at_rec(d_mesh[lvl + 1], idx))
            for lvl, (e, idx) in enumerate(zip(geometry["up"], graph["mesh_up_edge_index"]))
        ]
        out["down"] = [
            features(e, at_rec(d_mesh[lvl], idx))
            for lvl, (e, idx) in enumerate(zip(geometry["down"], graph["mesh_down_edge_index"]))
        ]
    else:
        out["m2m"] = features(geometry["m2m"], at_rec(d_mesh[0], graph["m2m_edge_index"]))
    return out


def geometry(
    grid_xy: torch.Tensor,
    mesh_xy: List[torch.Tensor],
    num_interior: int,
    graph: Dict[str, object],
    hierarchical: bool,
) -> Dict[str, object]:
    """Edge vectors of all edge sets (see edge_features)."""
    geo = {
        "num_interior": num_interior,
        "mesh_sizes": [len(x) for x in mesh_xy],
        "g2m": edge_vectors(grid_xy, mesh_xy[0], graph["g2m_edge_index"]),
        "m2g": edge_vectors(mesh_xy[0], grid_xy, graph["m2g_edge_index"]),
    }
    if hierarchical:
        geo["m2m"] = [
            edge_vectors(x, x, idx) for x, idx in zip(mesh_xy, graph["m2m_edge_index"])
        ]
        geo["up"] = [
            edge_vectors(mesh_xy[lvl], mesh_xy[lvl + 1], idx)
            for lvl, idx in enumerate(graph["mesh_up_edge_index"])
        ]
        geo["down"] = [
            edge_vectors(mesh_xy[lvl + 1], mesh_xy[lvl], idx)
            for lvl, idx in enumerate(graph["mesh_down_edge_index"])
        ]
    else:
        geo["m2m"] = edge_vectors(mesh_xy[0], mesh_xy[0], graph["m2m_edge_index"])
    return geo
