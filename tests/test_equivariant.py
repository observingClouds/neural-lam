# Third-party
import math

import numpy as np
import torch

# First-party
from neural_lam.equivariant import (
    CLinear,
    EquiInteractionNet,
    TransportBlock,
    edge_frame,
    mesh_displacements,
    radius_edges,
)


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


def rotate(v, R):
    """Rotate (..., 2) vectors by R."""
    return v @ R.T


def lattice(n=12, spacing=1.0):
    """Triangular lattice points (km)."""
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    x = spacing * (ii + 0.5 * jj)
    y = spacing * (np.sqrt(3) / 2 * jj)
    return np.stack([x.ravel(), y.ravel()], 1)


def test_clinear_equivariant():
    torch.manual_seed(0)
    lin = CLinear(5, 3)
    v = torch.randn(2, 7, 5, 2)
    R = rot(0.7)
    assert torch.allclose(lin(rotate(v, R)), rotate(lin(v), R), atol=1e-5)


def test_interaction_net_equivariant():
    torch.manual_seed(0)
    pos = torch.tensor(lattice(8), dtype=torch.float32)
    ei = torch.tensor(radius_edges(pos.numpy(), 1.5), dtype=torch.long)
    # add zero-length edges (as up/down edges between coincident nodes)
    evec = pos[ei[1]] - pos[ei[0]]
    n, dim, vdim, B = len(pos), 16, 4, 2
    net = EquiInteractionNet(dim, vdim, hidden_layers=1).eval()
    s = torch.randn(B, n, dim)
    v = torch.randn(B, n, vdim, 2)
    e_rep = torch.randn(B, ei.shape[1], dim)
    (s1, v1), e1 = net((s, v), (s, v), e_rep, ei, edge_frame(evec))
    R = rot(1.234)
    vr = rotate(v, R)
    (s2, v2), e2 = net((s, vr), (s, vr), e_rep, ei, edge_frame(rotate(evec, R)))
    assert torch.allclose(s1, s2, atol=1e-4)
    assert torch.allclose(e1, e2, atol=1e-4)
    assert torch.allclose(rotate(v1, R), v2, atol=1e-4)


def test_transport_block_equivariant():
    torch.manual_seed(0)
    pos = lattice(10)
    ei = torch.tensor(radius_edges(pos, 3.0), dtype=torch.long)
    pos = torch.tensor(pos, dtype=torch.float32)
    evec = pos[ei[1]] - pos[ei[0]]
    n, dim, vdim = len(pos), 8, 4
    blk = TransportBlock(dim, vdim, heads=2, sigma_km=0.7, disp_scale_km=1.0)
    torch.nn.init.normal_(blk.disp.re.weight)
    torch.nn.init.normal_(blk.disp.im.weight)
    s = torch.randn(1, n, dim)
    v = torch.randn(1, n, vdim, 2)
    s1, v1 = blk((s, v), ei, evec)
    R = rot(-2.1)
    s2, v2 = blk((s, rotate(v, R)), ei, rotate(evec, R))
    assert torch.allclose(s1, s2, atol=1e-4)
    assert torch.allclose(rotate(v1, R), v2, atol=1e-4)


def test_transport_kernel_moves_field():
    """With D = d, the attention weights sample the field at x - d."""
    pos = lattice(30, spacing=1.0)
    ei = torch.tensor(radius_edges(pos, 4.0), dtype=torch.long)
    pos = torch.tensor(pos, dtype=torch.float32)
    evec = pos[ei[1]] - pos[ei[0]]
    d = torch.tensor([2.0, 1.0])
    sigma = 0.5
    diff = evec - d
    logits = -diff.pow(2).sum(-1) / (2 * sigma**2)
    # Third-party
    import torch_geometric as pyg

    w = pyg.utils.softmax(logits, ei[1], num_nodes=len(pos))
    f = torch.sin(pos[:, 0] / 3.0) + torch.cos(pos[:, 1] / 4.0)
    moved = torch.zeros(len(pos)).index_add_(0, ei[1], w * f[ei[0]])
    target = torch.sin((pos[:, 0] - d[0]) / 3.0) + torch.cos(
        (pos[:, 1] - d[1]) / 4.0
    )
    inner = (pos[:, 0] > 12) & (pos[:, 0] < 30) & (pos[:, 1] > 5) & (
        pos[:, 1] < 20
    )
    err = (moved - target)[inner].abs().max()
    unmoved = (f - target)[inner].abs().max()
    # Gaussian weights at sigma = spacing / 2: close to nearest-neighbour
    # sampling, error about |grad f| * spacing / 2
    assert err < 0.25 * unmoved, (err, unmoved)


def test_transport_fixed_disp_equivariant():
    """A fixed-displacement block is equivariant when d rotates with the input."""
    torch.manual_seed(0)
    pos = lattice(12, spacing=1.0)
    ei = torch.tensor(radius_edges(pos, 4.0), dtype=torch.long)
    pos = torch.tensor(pos, dtype=torch.float32)
    evec = pos[ei[1]] - pos[ei[0]]
    blk = TransportBlock(16, 8, heads=4, sigma_km=0.7, disp_scale_km=5.0,
                         fixed_disp=True)
    assert blk.disp is None
    n = len(pos)
    s = torch.randn(2, n, 16)
    v = torch.randn(2, n, 8, 2)
    d = torch.randn(2, 2) * 2
    th = 0.8
    rot = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    s1, v1 = blk((s, v), ei, evec, disp_km=d)
    s2, v2 = blk((s, v @ rot.T), ei, evec @ rot.T, disp_km=d @ rot.T)
    assert torch.allclose(s1, s2, atol=1e-4)
    assert torch.allclose(v1 @ rot.T, v2, atol=1e-4)


def test_mesh_displacements_and_per_node_disp():
    """Grid displacement averaged onto mesh levels; per-node D equals uniform D."""
    # 6 interior + 2 boundary grid nodes -> 3 level-0 nodes -> 2 level-1 nodes
    g2m = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 1, 1, 2, 2, 2, 0]])
    up = [torch.tensor([[0, 1, 2], [0, 0, 1]])]
    d = torch.arange(12, dtype=torch.float32).view(1, 6, 2)
    out = mesh_displacements(d, 6, g2m, [3, 2], up)
    assert torch.allclose(out[0][0, 0], d[0, :2].mean(0))  # boundary senders ignored
    assert torch.allclose(out[0][0, 2], d[0, 4:6].mean(0))
    assert torch.allclose(out[1][0, 0], out[0][0, :2].mean(0))
    # a level-0 node without interior senders takes the domain mean
    out = mesh_displacements(d, 6, g2m[:, :4], [3, 2], up)
    assert torch.allclose(out[0][0, 2], d[0].mean(0))

    torch.manual_seed(0)
    pos = lattice(8, spacing=1.0)
    ei = torch.tensor(radius_edges(pos, 3.0), dtype=torch.long)
    pos = torch.tensor(pos, dtype=torch.float32)
    evec = pos[ei[1]] - pos[ei[0]]
    blk = TransportBlock(8, 4, heads=2, sigma_km=0.7, disp_scale_km=5.0,
                         fixed_disp=True)
    s, v = torch.randn(1, len(pos), 8), torch.randn(1, len(pos), 4, 2)
    dd = torch.tensor([[1.5, -0.5]])
    a = blk((s, v), ei, evec, disp_km=dd)
    b = blk((s, v), ei, evec, disp_km=dd[:, None].expand(1, len(pos), 2))
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])
