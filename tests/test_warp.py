# Third-party
import numpy as np
import pytest
import torch

# First-party
from neural_lam.warp import (
    DisplacementEstimator,
    GridRaster,
    band_states,
    boundary_state_columns,
    tangent_plane_km,
)

LAT0, LON0 = 13.6, -57.8


def scattered_grid(
    spacing=0.3, half=(25.0, 20.0), interior_half=(14.0, 10.0), seed=0
):
    """Jittered triangular lattice in km around (LON0, LAT0), interior nodes first."""
    rng = np.random.default_rng(seed)
    ys = np.arange(-half[1], half[1], spacing * np.sqrt(3) / 2)
    pts = []
    for i, y in enumerate(ys):
        xs = np.arange(-half[0], half[0], spacing) + (spacing / 2) * (i % 2)
        pts.append(np.c_[xs, np.full_like(xs, y)])
    xy = (
        np.concatenate(pts)
        + rng.uniform(-0.05, 0.05, (sum(map(len, pts)), 2)) * spacing
    )
    interior = (np.abs(xy[:, 0]) < interior_half[0]) & (
        np.abs(xy[:, 1]) < interior_half[1]
    )
    xy = np.concatenate([xy[interior], xy[~interior]])
    lat = LAT0 + xy[:, 1] / 111.2
    lon = LON0 + xy[:, 0] / (111.2 * np.cos(np.deg2rad(LAT0)))
    return np.c_[lon, lat], int(interior.sum())


def blobs(xy, n=80, seed=1, channels=2):
    """Sum of Gaussian blobs (1.5-4 km) at positions xy (N, 2) km -> (N, channels)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((len(xy), channels))
    for c in range(channels):
        centres = rng.uniform(-45, 45, (n, 2))
        sig = rng.uniform(1.5, 4.0, n)
        amp = rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.5, n)
        d2 = ((xy[:, None, :] - centres[None]) ** 2).sum(-1)
        out[:, c] = (amp * np.exp(-0.5 * d2 / sig**2)).sum(1)
    return out / out.std(0)


@pytest.fixture(scope="module")
def setup():
    lon_lat, n_int = scattered_grid()
    raster = GridRaster(lon_lat, n_int, dx_km=0.25)
    xy = tangent_plane_km(lon_lat)
    return lon_lat, n_int, raster, xy


def test_raster_reproduces_linear_field(setup):
    _, n_int, raster, xy = setup
    f = torch.tensor(
        2.0 * xy[:, :1] - 0.5 * xy[:, 1:] + 3.0, dtype=torch.float32
    )[None]
    r = raster.to_raster(f)
    back = raster.sample(r, raster.interior_xy[None])
    assert torch.allclose(back[0, :, 0], f[0, :n_int, 0], atol=1e-3)


def test_warp_matches_shifted_field(setup):
    _, n_int, raster, xy = setup
    d = np.array([4.3, -2.7])
    prev = torch.tensor(blobs(xy), dtype=torch.float32)[None]
    cur = torch.tensor(blobs(xy - d), dtype=torch.float32)[None]
    disp = torch.tensor(d, dtype=torch.float32).expand(1, n_int, 2)
    out, ok = raster.warp(prev, disp, return_valid=True)
    assert ok.all()
    err = (out - cur[:, :n_int]).pow(2).mean().sqrt() / cur[:, :n_int].std()
    assert err < 0.03, err


def test_warp_is_differentiable_in_disp(setup):
    _, n_int, raster, xy = setup
    prev = torch.tensor(blobs(xy), dtype=torch.float32)[None]
    disp = torch.full((1, n_int, 2), 1.0, requires_grad=True)
    raster.warp(prev, disp).pow(2).sum().backward()
    assert torch.isfinite(disp.grad).all() and disp.grad.abs().sum() > 0


@pytest.mark.parametrize("d", [(4.3, -2.7), (-6.1, 1.4), (0.0, 0.0)])
def test_estimator_recovers_uniform_shift(setup, d):
    _, n_int, raster, xy = setup
    d = np.array(d)
    prev = torch.tensor(blobs(xy), dtype=torch.float32)[None]
    cur = torch.tensor(blobs(xy - d), dtype=torch.float32)[None]
    est = DisplacementEstimator(raster, tile_km=10, stride_km=5, max_shift_km=8)
    disp = est(prev, cur)
    assert disp.shape == (1, n_int, 2)
    err = (disp[0] - torch.tensor(d, dtype=torch.float32)).norm(dim=1)
    assert err.median() < 0.15 and err.max() < 0.6, (err.median(), err.max())


def test_estimator_then_warp_predicts_next_step(setup):
    """Steady motion: displacement from (t-1, t), warp t -> t+1."""
    _, n_int, raster, xy = setup
    d = np.array([5.0, 2.0])
    x = [
        torch.tensor(blobs(xy - k * d), dtype=torch.float32)[None]
        for k in range(3)
    ]
    est = DisplacementEstimator(raster, tile_km=10, stride_km=5, max_shift_km=8)
    pred = raster.warp(x[1], est(x[0], x[1]))
    truth = x[2][:, :n_int]
    persistence = (x[1][:, :n_int] - truth).pow(2).mean().sqrt()
    err = (pred - truth).pow(2).mean().sqrt()
    assert err < 0.1 * persistence, (err, persistence)


def test_warp_all_nodes_lowpass_keeps_linear_field(setup):
    # a Gaussian low-pass keeps a linear field, so the low-passed field moved
    # by d is the field at x - d, at all nodes whose departure point is valid
    _, n_int, raster, xy = setup
    f = torch.tensor(0.7 * xy[:, :1] + 0.2 * xy[:, 1:], dtype=torch.float32)
    d = torch.tensor([3.0, -2.0])
    disp = d.expand(1, len(xy), 2)
    out, ok = raster.warp(f[None], disp, return_valid=True, lowpass_km=3.0)
    want = 0.7 * (xy[:, 0] - 3.0) + 0.2 * (xy[:, 1] + 2.0)
    # away from the raster border (reflecting padding of the low-pass)
    inner = (np.abs(xy[:, 0]) < 20) & (np.abs(xy[:, 1]) < 15)
    sel = torch.tensor(inner) & ok[0]
    assert sel[:n_int].all()
    err = (out[0, :, 0] - torch.tensor(want, dtype=torch.float32))[sel]
    assert err.abs().max() < 0.02


def test_boundary_state_columns_roundtrip():
    state = ["a", "b", "c"]
    bnd = ["b", "x", "a"]  # "c" is not a boundary variable
    past, future = 2, 1
    window = past + future + 1
    s_mean, s_std = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 1.0])
    b_mean, b_std = np.array([2.5, 0.0, 0.5]), np.array([3.0, 1.0, 1.5])
    cols, scale, offset = boundary_state_columns(
        state, bnd, past, future, s_mean, s_std, b_mean, b_std
    )
    # physical values per (variable, window), stacked variable-major
    rng = np.random.default_rng(0)
    phys = rng.normal(size=(5, len(bnd), window))  # 5 boundary nodes
    std_b = (phys - b_mean[:, None]) / b_std[:, None]
    forcing = torch.tensor(
        np.concatenate([std_b.reshape(5, -1), np.zeros((5, window))], 1),
        dtype=torch.float32,
    )[
        None
    ]  # time deltas last
    prev, cur = band_states(forcing, cols, scale, offset)
    for i, name in enumerate(state):
        if name not in bnd:
            assert (cols[i] == -1).all()
            assert prev[0, :, i].abs().max() == 0
            continue
        j = bnd.index(name)
        for got, w in ((prev, -2), (cur, -1)):
            want = (phys[:, j, past + w] - s_mean[i]) / s_std[i]
            np.testing.assert_allclose(got[0, :, i], want, atol=1e-5)


def test_warp_nearest_keeps_all_or_nothing_field(setup):
    """Nearest-neighbour warp: zero shift is the identity, a shifted 0/value
    field keeps only values of the field (no fractional values at edges), and
    the moved blobs land where the shifted field has them."""
    _, n_int, raster, xy = setup
    f = blobs(xy, channels=1)
    cloud = np.where(f > 0.8, f, 0.0)  # all-or-nothing
    field = torch.tensor(cloud, dtype=torch.float32)[None]
    zero = torch.zeros(1, n_int, 2)
    assert torch.equal(raster.warp_nearest(field, zero), field[:, :n_int])
    d = torch.tensor([1.3, -0.7])
    out = raster.warp_nearest(field, d.expand(1, n_int, 2))[0, :, 0].numpy()
    assert np.isin(out, cloud.astype(np.float32)).all()
    # compare with the field moved exactly: cells agree away from cloud edges
    moved = np.where(blobs(xy - d.numpy(), channels=1) > 0.8, 1, 0)[:n_int, 0]
    assert np.mean((out > 0) == (moved > 0)) > 0.97
    lin = raster.warp(field, d.expand(1, n_int, 2))[0, :, 0].numpy()
    frac = lambda a: np.mean((a > 1e-6) & (a < 0.8))  # noqa: E731
    assert frac(out) == 0 and frac(lin) > frac(out)
