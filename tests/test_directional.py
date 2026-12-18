"""Tests of the directional edge features (neural_lam.directional)."""

import numpy as np
import torch

from neural_lam import directional


def test_features_along_across_size():
    # edges pointing east and north, 2 km long; d 4 km to the east
    e = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    d = torch.tensor([[[4.0, 0.0], [4.0, 0.0]]])
    f = directional.features((e, 0.0), d)[0]
    # east edge: d is 2 edge lengths along it
    assert torch.allclose(f[0], torch.tensor([2.0, 0.0, 2.0]))
    # north edge: d is across it, e x d = 0 * 0 - 2 * 4 = -8, / 4 = -2
    assert torch.allclose(f[1], torch.tensor([0.0, -2.0, 2.0]))


def test_features_rotate_with_the_frame():
    # rotating edges and displacement together leaves the features unchanged
    rng = np.random.default_rng(0)
    e = torch.tensor(rng.normal(size=(50, 2)), dtype=torch.float32)
    d = torch.tensor(rng.normal(size=(1, 50, 2)), dtype=torch.float32)
    a = 0.7
    rot = torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=torch.float32)
    f0 = directional.features((e, 0.1), d)
    f1 = directional.features((e @ rot.T, 0.1), d @ rot.T)
    assert torch.allclose(f0, f1, atol=1e-5)


def test_scatter_mean_and_fallback():
    vals = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]]])  # (1, 3, 2)
    # receivers: 0 <- senders 0, 1; 1 <- sender 2; 2 <- none
    idx = torch.tensor([[0, 1, 2], [0, 0, 1]])
    fb = torch.tensor([[-1.0, -1.0]])
    out = directional.scatter_mean(vals, idx, 3, fb)[0]
    assert torch.allclose(out, torch.tensor([[2.0, 1.0], [5.0, 4.0], [-1.0, -1.0]]))


def test_mesh_displacements_skip_boundary_senders():
    # 2 interior cells, 1 boundary cell; 2 level-0 mesh nodes; 1 level-1 node
    d_grid = torch.tensor([[[1.0, 0.0], [3.0, 0.0]]])
    g2m = torch.tensor([[0, 1, 2, 2], [0, 0, 0, 1]])  # node 1 only from the band
    up = torch.tensor([[0, 1], [0, 0]])
    lv = directional.mesh_displacements(d_grid, 2, g2m, [2, 1], [up])
    assert torch.allclose(lv[0][0], torch.tensor([[2.0, 0.0], [2.0, 0.0]]))  # mean, fallback
    assert torch.allclose(lv[1][0], torch.tensor([[2.0, 0.0]]))


def test_geometry_and_edge_features_hierarchical():
    # a tiny graph in lon/lat near the equator: grid of 3 interior + 1 boundary
    # cells, 2 mesh levels
    km = 1 / 111.2  # degrees per km, roughly
    interior = np.array([[0.0, 0.0], [km, 0.0], [0.0, km]])
    boundary = np.array([[2 * km, 0.0]])
    mesh = [np.array([[0.0, 0.0], [km, 0.0]]), np.array([[0.5 * km, 0.0]])]
    grid_xy, mesh_xy = directional.node_positions_km(interior, boundary, mesh)
    graph = {
        "g2m_edge_index": torch.tensor([[0, 1, 3], [0, 1, 1]]),
        "m2g_edge_index": torch.tensor([[0, 1, 0], [0, 1, 2]]),
        "m2m_edge_index": [torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0], [0]])],
        "mesh_up_edge_index": [torch.tensor([[0, 1], [0, 0]])],
        "mesh_down_edge_index": [torch.tensor([[0, 0], [0, 1]])],
    }
    geo = directional.geometry(grid_xy, mesh_xy, 3, graph, hierarchical=True)
    # the m2m edge 0 -> 1 points east, about 1 km
    assert np.allclose(geo["m2m"][0][0][0].numpy(), [1.0, 0.0], atol=0.01)
    d_grid = torch.tensor([[[2.0, 0.0]] * 3])
    f = directional.edge_features(d_grid, geo, graph, hierarchical=True)
    # a 2 km eastward shift is 2 edge lengths along the eastward edge, -2 along the
    # westward one
    assert np.allclose(f["m2m"][0][0, :, 0].numpy(), [2.0, -2.0], atol=0.03)
    assert f["g2m"].shape == (1, 3, 3) and f["m2g"].shape == (1, 3, 3)
    assert f["up"][0].shape == (1, 2, 3) and f["down"][0].shape == (1, 2, 3)
    # the self-loop on level 1 has no length: finite features
    assert torch.isfinite(f["m2m"][1]).all()
    # both up edges are 0.5 km long, above the floor (0.25 km): |d| / |e| = 4
    assert np.allclose(f["up"][0][0, :, 2].numpy(), [4.0, 4.0], atol=0.05)
