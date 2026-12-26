"""
Warping of grid fields by a displacement field, and estimation of the displacement
from two consecutive states, for advect-then-correct models and transport tests
(docs/l7d23_next_experiments.md in the experiment repository, phase 2).

The grid nodes (interior followed by boundary, as stacked by neural-lam) are scattered
points. They are interpolated linearly (Delaunay barycentric weights, precomputed) onto
a regular raster in a local tangent plane in km, from which fields are sampled
bilinearly (as ``torch.nn.functional.grid_sample``), differentiably with respect to the
sample positions:

    raster = GridRaster(grid_lon_lat, num_interior)
    estimator = DisplacementEstimator(raster)
    disp = estimator(x_prev, x_cur)          # (B, num_interior, 2) km, east/north
    x_adv = raster.warp(x_cur, disp)         # x_cur moved by disp: x_cur(x - disp)

Displacements are in km per step in the (east, north) tangent plane around the centre
of the grid. A field ``f`` moved by ``d`` is ``f(x - d)``.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import Delaunay, cKDTree
from torch import nn

EARTH_RADIUS_KM = 6371.0


def tangent_plane_km(lon_lat: np.ndarray) -> np.ndarray:
    """
    Gnomonic (east, north) coordinates in km around the mean position.

    lon_lat: (N, 2) longitude, latitude in degrees (neural-lam's stacked lat-lons
    have longitude first). Distortion is below 0.1 % within 100 km of the centre.
    """
    lon, lat = np.deg2rad(lon_lat[:, 0]), np.deg2rad(lon_lat[:, 1])
    xyz = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1
    )
    centre = xyz.mean(0)
    centre /= np.linalg.norm(centre)
    east = np.cross([0.0, 0.0, 1.0], centre)
    east /= np.linalg.norm(east)
    north = np.cross(centre, east)
    proj = np.stack([xyz @ east, xyz @ north], axis=1) / (xyz @ centre)[:, None]
    return proj * EARTH_RADIUS_KM


class GridRaster(nn.Module):
    """
    Linear interpolation from scattered grid nodes to a regular raster, and bilinear
    sampling of the raster at arbitrary positions.

    Parameters
    ----------
    grid_lon_lat : (N, 2) array, longitude and latitude in degrees of all grid nodes,
        interior first.
    num_interior : number of interior nodes (the first ones).
    dx_km : raster spacing. About the node spacing keeps the interpolation error
        small; the ICON level-7 cells are 0.24 km apart.
    max_gap_km : pixels farther than this from the nearest node, or in Delaunay
        triangles with an edge longer than this (concave gaps), are invalid. They
        take the value of the nearest node, so that the raster has no holes.
    """

    def __init__(
        self,
        grid_lon_lat,
        num_interior: int,
        dx_km: float = 0.25,
        max_gap_km: float = 1.0,
    ):
        super().__init__()
        lon_lat = np.asarray(grid_lon_lat, dtype=np.float64)
        xy = tangent_plane_km(lon_lat)
        self.num_interior = int(num_interior)
        self.dx_km = float(dx_km)

        x0, y0 = xy.min(0) - dx_km
        x1, y1 = xy.max(0) + dx_km
        nx = int(np.ceil((x1 - x0) / dx_km)) + 1
        ny = int(np.ceil((y1 - y0) / dx_km)) + 1
        px, py = np.meshgrid(
            x0 + dx_km * np.arange(nx), y0 + dx_km * np.arange(ny)
        )
        pix = np.stack([px.ravel(), py.ravel()], axis=1)

        tri = Delaunay(xy)
        simplex = tri.find_simplex(pix)
        inside = simplex >= 0
        idx = np.zeros((len(pix), 3), np.int64)
        w = np.zeros((len(pix), 3), np.float64)
        s = simplex[inside]
        idx[inside] = tri.simplices[s]
        trans = tri.transform[s]  # (P, 3, 2): inverse affine and offset
        b = np.einsum("pij,pj->pi", trans[:, :2], pix[inside] - trans[:, 2])
        w[inside] = np.c_[b, 1.0 - b.sum(1)]
        # long triangle edges: interpolation across a gap of the node set
        corners = xy[idx[inside]]
        edge = np.max(
            np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2),
            axis=1,
        )
        dist, nearest = cKDTree(xy).query(pix)
        valid = np.zeros(len(pix), bool)
        valid[inside] = edge <= max_gap_km
        valid &= dist <= max_gap_km
        # invalid pixels: value of the nearest node
        idx[~valid] = nearest[~valid, None]
        w[~valid] = [1.0, 0.0, 0.0]

        self.shape = (ny, nx)
        self.origin = (float(x0), float(y0))
        self.register_buffer("pix_idx", torch.tensor(idx), persistent=False)
        self.register_buffer(
            "pix_w", torch.tensor(w, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "valid",
            torch.tensor(valid.reshape(ny, nx), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "node_xy", torch.tensor(xy, dtype=torch.float32), persistent=False
        )
        # the 4 nearest nodes of every pixel (for warp_nearest): the nearest node
        # of any point is among those of its nearest pixel (some nodes are the
        # nearest of no pixel centre, so one node per pixel is not enough)
        _, near4 = cKDTree(xy).query(pix, k=4)
        self.register_buffer(
            "pix_near4", torch.tensor(near4, dtype=torch.long), persistent=False
        )

    @property
    def interior_xy(self) -> torch.Tensor:
        """(num_interior, 2) positions of the interior nodes in km."""
        return self.node_xy[: self.num_interior]

    def to_raster(self, field: torch.Tensor) -> torch.Tensor:
        """
        field: (B, N, C) values at all grid nodes -> (B, C, ny, nx) raster.
        """
        field = field.float()
        g = field[:, self.pix_idx]  # (B, P, 3, C)
        r = (g * self.pix_w[None, :, :, None]).sum(2)  # (B, P, C)
        return r.permute(0, 2, 1).reshape(
            field.shape[0], field.shape[2], *self.shape
        )

    def sample(self, raster: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """
        Bilinear values of raster (B, C, ny, nx) at positions xy (B, M, 2) km
        -> (B, M, C). Positions outside the raster take the border value. As
        grid_sample(align_corners=True, padding_mode="border"), but with a
        deterministic backward (indexed gather instead of grid_sample, whose
        CUDA backward is not deterministic).
        """
        ny, nx = self.shape
        b, c = raster.shape[:2]
        px = ((xy[..., 0].float() - self.origin[0]) / self.dx_km).clamp(
            0, nx - 1
        )
        py = ((xy[..., 1].float() - self.origin[1]) / self.dx_km).clamp(
            0, ny - 1
        )
        x0 = px.detach().floor().clamp(max=nx - 2).long()
        y0 = py.detach().floor().clamp(max=ny - 2).long()
        wx, wy = (px - x0)[..., None], (py - y0)[..., None]  # (B, M, 1)
        flat = raster.float().reshape(b, c, -1).transpose(1, 2)  # (B, P, C)

        def at(yy, xx):
            idx = (yy * nx + xx)[..., None].expand(-1, -1, c)
            return torch.gather(flat, 1, idx)  # (B, M, C)

        top = at(y0, x0) * (1 - wx) + at(y0, x0 + 1) * wx
        bottom = at(y0 + 1, x0) * (1 - wx) + at(y0 + 1, x0 + 1) * wx
        return top * (1 - wy) + bottom * wy

    def lowpass(self, raster: torch.Tensor, cutoff_km: float) -> torch.Tensor:
        """
        Gaussian low-pass of a raster (B, C, ny, nx), keeping scales above
        cutoff_km (sigma = cutoff_km / 5.34, half power at the cutoff, as in
        analysis/advection_oracle_scales.py). Reflecting borders.
        """
        sig = cutoff_km / 5.34 / self.dx_km
        r = max(1, int(np.ceil(3 * sig)))
        x = torch.arange(-r, r + 1, device=raster.device, dtype=torch.float32)
        g = torch.exp(-0.5 * (x / sig) ** 2)
        g = g / g.sum()
        c = raster.shape[1]
        z = F.pad(raster.float(), (r, r, r, r), mode="reflect")
        z = F.conv2d(z, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        return F.conv2d(z, g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    def warp(
        self,
        field: torch.Tensor,
        disp: torch.Tensor,
        return_valid: bool = False,
        lowpass_km: Optional[float] = None,
    ):
        """
        Move a field by a displacement: out(x) = field(x - disp(x)) at the first M
        grid nodes, where M = disp.shape[1] (num_interior: the interior; N: all
        nodes).

        field: (B, N, C) at all grid nodes (interior + boundary); disp: (B, M, 2)
        km. Departure points outside the valid raster (beyond the boundary band)
        keep the undisplaced value. With lowpass_km, the field is low-passed
        (GridRaster.lowpass) before sampling, the undisplaced fallback included.
        With return_valid, also returns the (B, M) mask of departure points inside
        the valid raster. Differentiable with respect to field and disp.
        """
        m = disp.shape[1]
        raster = self.to_raster(field)
        if lowpass_km:
            raster = self.lowpass(raster, lowpass_km)
            here = None
        else:
            here = field[:, :m].float()
        out, ok = self.warp_raster(raster, disp, here)
        out = out.to(field.dtype)
        return (out, ok) if return_valid else out

    def warp_nearest(self, field: torch.Tensor, disp: torch.Tensor):
        """
        As warp, but with nearest-neighbour instead of linear interpolation:
        out(x) = field at the node nearest to x - disp(x) (the nearest of the 4
        nearest nodes of the pixel nearest to the departure point; a zero
        displacement gives the field itself). Keeps the values of the field, so a
        field that is either 0 or a value (all-or-nothing cloud, rain) stays so.
        field: (B, N, C) at all nodes; disp: (B, M, 2) km -> (B, M, C).
        Departure points outside the valid raster keep the undisplaced value.
        Differentiable with respect to field, not disp.
        """
        ny, nx = self.shape
        m = disp.shape[1]
        dep = self.node_xy[None, :m] - disp.float()
        px = ((dep[..., 0] - self.origin[0]) / self.dx_km).round().long()
        py = ((dep[..., 1] - self.origin[1]) / self.dx_km).round().long()
        inside = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
        pix = py.clamp(0, ny - 1) * nx + px.clamp(0, nx - 1)  # (B, M)
        ok = inside & (self.valid.flatten()[pix] > 0.5)
        cand = self.pix_near4[pix]  # (B, M, 4)
        dist = ((self.node_xy[cand] - dep[..., None, :]) ** 2).sum(-1)
        node = torch.gather(cand, -1, dist.argmin(-1, keepdim=True))[..., 0]
        c = field.shape[-1]
        out = torch.gather(field, 1, node[..., None].expand(-1, -1, c))
        return torch.where(ok[..., None], out, field[:, :m])

    def warp_raster(
        self,
        raster: torch.Tensor,
        disp: torch.Tensor,
        here: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        As warp, from a raster (B, C, ny, nx) (e.g. to move one raster by several
        displacements). here: (B, M, C) values for departure points outside the
        valid raster (default: the raster at the node itself). Returns the moved
        values (B, M, C) and the validity mask (B, M).
        """
        m = disp.shape[1]
        xy = self.node_xy[None, :m].expand(disp.shape[0], -1, -1)
        dep = xy - disp.float()
        out = self.sample(raster, dep)
        ok = self.sample(
            self.valid[None, None].expand(dep.shape[0], 1, -1, -1), dep
        )
        ok = ok[..., 0] > 0.999
        if here is None:
            here = self.sample(raster, xy)
        return torch.where(ok[..., None], out, here), ok


def _nanmedian(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Lower median over dim ignoring NaN (as torch.nanmedian; NaN if all are NaN),
    by sorting: torch's CUDA median has no deterministic implementation.
    """
    count = torch.isfinite(x).sum(dim, keepdim=True)
    srt = torch.sort(torch.nan_to_num(x, nan=float("inf")), dim=dim).values
    idx = ((count - 1).clamp(min=0) // 2).long()
    med = torch.gather(srt, dim, idx).squeeze(dim)
    return torch.where(count.squeeze(dim) > 0, med, torch.nan)


def _box_sums(x: torch.Tensor, k: int) -> torch.Tensor:
    """Sums over all k x k windows of x (..., H, W) -> (..., H-k+1, W-k+1)."""
    c = F.pad(x.cumsum(-1).cumsum(-2), (1, 0, 1, 0))
    return c[..., k:, k:] - c[..., :-k, k:] - c[..., k:, :-k] + c[..., :-k, :-k]


class DisplacementEstimator(nn.Module):
    """
    Displacement per step from two consecutive states, by normalized cross-
    correlation per tile (as analysis/advection_oracle_scales.py), on a coarsened
    copy of the raster. Uses only the two given states, so it is truth-free when
    they are the model's inputs. No gradient.

    Parameters
    ----------
    raster : the GridRaster of the grid.
    tile_km : tile size. The displacement is one vector per tile.
    stride_km : distance between tile centres (tiles overlap if < tile_km).
    max_shift_km : search radius.
    dx_km : spacing of the coarsened raster used for the search (a multiple of the
        raster spacing).
    min_corr : tiles whose best correlation (mean over channels) is below this
        have no estimate and are filled from their neighbours.
    min_valid : tiles with a smaller fraction of valid raster pixels have no
        estimate.
    smooth_km : Gaussian smoothing of the tile displacements (normalized
        convolution, which also fills tiles without estimate).
    max_dev_km : tiles whose displacement differs by more than this from the
        median of their 3 x 3 neighbourhood have no estimate (outliers, e.g. where
        the structure came from outside the raster).

    Only offsets at which the matched region of the earlier state lies entirely on
    valid raster pixels are considered, so that zero-filled areas outside the grid
    cannot produce a match.
    """

    def __init__(
        self,
        raster: GridRaster,
        tile_km: float = 20.0,
        stride_km: float = 5.0,
        max_shift_km: float = 12.0,
        dx_km: float = 0.5,
        min_corr: float = 0.3,
        min_valid: float = 0.8,
        smooth_km: float = 5.0,
        max_dev_km: float = 2.0,
    ):
        super().__init__()
        self.raster = raster
        self.pool = max(1, int(round(dx_km / raster.dx_km)))
        self.dx = raster.dx_km * self.pool
        self.tile = int(round(tile_km / self.dx))
        self.stride = max(1, int(round(stride_km / self.dx)))
        self.shift = int(round(max_shift_km / self.dx))
        self.min_corr = min_corr
        self.min_valid = min_valid
        self.smooth = smooth_km / (self.stride * self.dx)  # in tile-grid units
        self.max_dev_km = max_dev_km

    def _tiles(self, r: torch.Tensor, size: int, pad: int) -> torch.Tensor:
        """(B, C, H, W) -> (B, L, C, size, size) windows at the tile positions."""
        b, c = r.shape[:2]
        if pad:
            r = F.pad(r, (pad, pad, pad, pad))
        u = F.unfold(r, kernel_size=size, stride=self.stride)  # (B, C*s*s, L)
        return u.view(b, c, size, size, -1).permute(0, 4, 1, 2, 3)

    @torch.no_grad()
    def tile_displacements(
        self,
        prev: torch.Tensor,
        cur: torch.Tensor,
        channels: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Displacement per tile.

        prev, cur: (B, N, C) states at t-1 and t at all grid nodes, standardized.
        Returns (disp (B, Ly, Lx, 2) km, corr (B, Ly, Lx), ok (B, Ly, Lx) bool,
        centres (Ly, Lx, 2) km).
        """
        if channels is not None:
            prev, cur = prev[..., list(channels)], cur[..., list(channels)]
        rp, rc = self.raster.to_raster(prev), self.raster.to_raster(cur)
        valid = self.raster.valid[None, None]
        if self.pool > 1:
            rp = F.avg_pool2d(rp, self.pool)
            rc = F.avg_pool2d(rc, self.pool)
            valid = F.avg_pool2d(valid, self.pool)
        vbin = (valid > 0.999).float()
        rp, rc = rp * vbin, rc * vbin
        b, c, h, w = rc.shape
        t, s = self.tile, self.shift
        if h < t or w < t:
            raise ValueError(f"raster {h}x{w} smaller than a tile ({t})")
        ly = (h - t) // self.stride + 1
        lx = (w - t) // self.stride + 1

        tiles = self._tiles(rc, t, 0)  # (B, L, C, t, t)
        wins = self._tiles(rp, t + 2 * s, s)  # (B, L, C, W, W)
        vfrac = self._tiles(vbin, t, 0).mean((-1, -2, -3))[0]  # (L,)
        # fraction of valid pixels in the matched region, per offset
        cover = _box_sums(self._tiles(vbin, t + 2 * s, s)[:, :, 0], t) / (t * t)

        tiles = tiles - tiles.mean((-1, -2), keepdim=True)
        n = t * t
        size = (t + 2 * s, t + 2 * s)
        # correlation at all non-wrapping offsets o in [0, 2s]^2:
        # num[o] = sum_i wins[o + i] * tiles[i]
        num = torch.fft.irfft2(
            torch.fft.rfft2(wins, s=size)
            * torch.conj(torch.fft.rfft2(tiles, s=size)),
            s=size,
        )[..., : 2 * s + 1, : 2 * s + 1]
        s1 = _box_sums(wins, t)
        s2 = _box_sums(wins * wins, t)
        var_w = (s2 - s1 * s1 / n).clamp_min(1e-12)
        var_t = (tiles * tiles).sum((-1, -2), keepdim=True).clamp_min(1e-12)
        ncc = (num / torch.sqrt(var_w * var_t)).mean(2)  # (B, L, 2s+1, 2s+1)
        ncc = torch.where(cover > 0.999, ncc, torch.full_like(ncc, -1.0))

        k = 2 * s + 1
        flat = ncc.flatten(-2)
        best, arg = flat.max(-1)
        oy, ox = arg // k, arg % k

        def subpixel(o, axis_vals):
            # parabolic peak refinement from the neighbours along one axis
            lo = axis_vals(torch.clamp(o - 1, min=0))
            mid = axis_vals(o)
            hi = axis_vals(torch.clamp(o + 1, max=k - 1))
            den = lo - 2 * mid + hi
            dlt = torch.where(
                den < -1e-6, 0.5 * (lo - hi) / den, torch.zeros_like(den)
            )
            inner = (o > 0) & (o < k - 1)
            return o.float() + torch.where(inner, dlt.clamp(-0.5, 0.5), 0.0)

        def gather(yy, xx):
            return flat.gather(-1, (yy * k + xx)[..., None])[..., 0]

        fy = subpixel(oy, lambda yy: gather(yy, ox))
        fx = subpixel(ox, lambda xx: gather(oy, xx))
        # window origin is the tile position - s: prev[pos - s + o] ~ cur[pos],
        # so the structure moved by d = s - o
        disp = (
            torch.stack([(s - fx), (s - fy)], -1) * self.dx
        )  # (B, L, 2) east, north
        # a peak next to an excluded offset or at the search border may be cut off
        # (the true match lies outside): no estimate
        blocked = F.pad((cover <= 0.999).float(), (1, 1, 1, 1), value=1.0)[
            0
        ]  # (L, k+2, k+2)
        blocked = blocked.flatten(-2)
        kp = k + 2
        edge = torch.zeros_like(best, dtype=torch.bool)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            pos = (oy + 1 + dy) * kp + (ox + 1 + dx)  # (B, L)
            edge |= (
                blocked[None]
                .expand(b, -1, -1)
                .gather(-1, pos[..., None])[..., 0]
                > 0
            )
        ok = (best >= self.min_corr) & (vfrac[None] >= self.min_valid) & ~edge
        ok = ok & ~self._outliers(
            disp.view(b, ly, lx, 2), ok.view(b, ly, lx)
        ).view(b, -1)

        cy = (
            self.raster.origin[1]
            + self.dx
            * (torch.arange(ly, device=rc.device) * self.stride + (t - 1) / 2)
            + (self.pool - 1) / 2 * self.raster.dx_km
        )
        cx = (
            self.raster.origin[0]
            + self.dx
            * (torch.arange(lx, device=rc.device) * self.stride + (t - 1) / 2)
            + (self.pool - 1) / 2 * self.raster.dx_km
        )
        centres = torch.stack(
            torch.meshgrid(cx, cy, indexing="xy"), -1
        )  # (Ly, Lx, 2)
        return (
            disp.view(b, ly, lx, 2),
            best.view(b, ly, lx),
            ok.view(b, ly, lx),
            centres,
        )

    def _outliers(self, disp: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """
        Tiles that deviate by more than max_dev_km from their 3 x 3 neighbourhood
        median, or that have fewer than 3 tiles with an estimate in it (themselves
        included): isolated estimates at the edge of the valid area can't be checked.
        """
        b, ly, lx, _ = disp.shape
        d = torch.where(
            ok[..., None], disp, torch.full_like(disp, float("nan"))
        )
        d = F.pad(d.permute(0, 3, 1, 2), (1, 1, 1, 1), value=float("nan"))
        nb = F.unfold(d, kernel_size=3).view(b, 2, 9, ly, lx)
        med = _nanmedian(nb, dim=2).permute(
            0, 2, 3, 1
        )  # (B, Ly, Lx, 2)
        dev = (disp - med).norm(dim=-1)
        count = torch.isfinite(nb[:, 0]).sum(1)  # (B, Ly, Lx)
        return ok & (
            (count < 3) | (torch.isfinite(dev) & (dev > self.max_dev_km))
        )

    def _fill_smooth(
        self, disp: torch.Tensor, ok: torch.Tensor
    ) -> torch.Tensor:
        """
        Normalized Gaussian convolution over the tile grid; fills tiles without
        estimate.
        """
        q = ok.float()[:, None]  # (B, 1, Ly, Lx)
        d = disp.permute(0, 3, 1, 2) * q  # (B, 2, Ly, Lx)
        sig = max(self.smooth, 1e-3)
        r = max(1, int(np.ceil(3 * sig)))
        x = torch.arange(-r, r + 1, device=disp.device, dtype=torch.float32)
        g = torch.exp(-0.5 * (x / sig) ** 2)
        g = g / g.sum()

        def blur(z):
            c = z.shape[1]
            z = F.conv2d(
                z,
                g.view(1, 1, 1, -1).expand(c, 1, 1, -1),
                padding=(0, r),
                groups=c,
            )
            return F.conv2d(
                z,
                g.view(1, 1, -1, 1).expand(c, 1, -1, 1),
                padding=(r, 0),
                groups=c,
            )

        num, den = blur(d), blur(q)
        out = num / den.clamp_min(1e-6)
        # tiles far from any estimate: median of the valid tiles (zero if none)
        far = den < 1e-3
        if far.any():
            for i in range(disp.shape[0]):
                sel = ok[i]
                med = (
                    _nanmedian(disp[i][sel], dim=0)
                    if sel.any()
                    else torch.zeros(2, device=disp.device)
                )
                out[i] = torch.where(far[i], med[:, None, None], out[i])
        return out  # (B, 2, Ly, Lx)

    @torch.no_grad()
    def forward(
        self,
        prev: torch.Tensor,
        cur: torch.Tensor,
        channels: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """
        Displacement per step at the interior nodes, (B, num_interior, 2) km
        (east, north), from the states prev (t-1) and cur (t), (B, N, C) at all grid
        nodes, standardized. channels: state channels to correlate (default all);
        the correlation is averaged over them.
        """
        disp, _, ok, centres = self.tile_displacements(prev, cur, channels)
        field = self._fill_smooth(disp, ok)  # (B, 2, Ly, Lx)
        # bilinear interpolation of the tile grid at the interior nodes
        c0 = centres[0, 0]
        ly, lx = centres.shape[:2]
        step = self.stride * self.dx
        xy = self.raster.interior_xy
        gx = (xy[:, 0] - c0[0]) / (step * max(lx - 1, 1)) * 2 - 1
        gy = (xy[:, 1] - c0[1]) / (step * max(ly - 1, 1)) * 2 - 1
        grid = torch.stack([gx, gy], -1)[None, :, None].expand(
            field.shape[0], -1, -1, -1
        )
        out = F.grid_sample(
            field,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return out[..., 0].permute(0, 2, 1)


def boundary_state_columns(
    state_names: Sequence[str],
    boundary_names: Sequence[str],
    num_past_steps: int,
    num_future_steps: int,
    state_mean,
    state_std,
    boundary_mean,
    boundary_std,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Where the state variables at t-1 and t are in neural-lam's windowed boundary
    forcing of the step that predicts t+1, and how to convert them to the
    standardization of the interior state.

    The windowed boundary forcing of a step is stacked variable-major
    (forcing_feature, window) with windows -num_past_steps ... num_future_steps
    relative to the target time t+1, followed by the time deltas; window -1 is t and
    window -2 is t-1. Needs num_past_steps >= 2 and boundary data at the step length
    of the interior.

    Returns
    -------
    cols : (S, 2) long, columns of t-1 and t per state variable; -1 where the
        variable is not a boundary forcing variable.
    scale, offset : (S,) float, interior-standardized = boundary column * scale +
        offset (zero for missing variables).
    """
    if num_past_steps < 2:
        raise ValueError(
            "The band states at t-1 and t need num_past_boundary_steps >= 2"
        )
    window = num_past_steps + num_future_steps + 1
    cols, scale, offset = [], [], []
    for i, name in enumerate(state_names):
        if name in boundary_names:
            j = list(boundary_names).index(name)
            base = j * window + num_past_steps
            cols.append([base - 2, base - 1])
            scale.append(boundary_std[j] / state_std[i])
            offset.append((boundary_mean[j] - state_mean[i]) / state_std[i])
        else:
            cols.append([-1, -1])
            scale.append(0.0)
            offset.append(0.0)
    return (
        torch.tensor(cols, dtype=torch.long),
        torch.tensor(scale, dtype=torch.float32),
        torch.tensor(offset, dtype=torch.float32),
    )


def band_states(
    boundary_forcing: torch.Tensor,
    cols: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    The interior-standardized state of the boundary band at t-1 and t, (B, Nb, S)
    each, from a step's windowed boundary forcing (B, Nb, D) (columns from
    boundary_state_columns; missing variables are zero).
    """
    b = boundary_forcing[..., cols.clamp(min=0)].float()  # (B, Nb, S, 2)
    b = b * scale[:, None] + offset[:, None]
    b = torch.where(cols >= 0, b, torch.zeros_like(b))
    return b[..., 0], b[..., 1]
