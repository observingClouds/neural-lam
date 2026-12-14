# Third-party
import torch


def get_metric(metric_name):
    """
    Get a defined metric with given name

    metric_name: str, name of the metric

    Returns:
    metric: function implementing the metric
    """
    metric_name_lower = metric_name.lower()
    assert (
        metric_name_lower in DEFINED_METRICS
    ), f"Unknown metric: {metric_name}"
    return DEFINED_METRICS[metric_name_lower]


def mask_and_reduce_metric(metric_entry_vals, mask, average_grid, sum_vars):
    """
    Masks and (optionally) reduces entry-wise metric values

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    metric_entry_vals: (..., N, d_state), prediction
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    # Only keep grid nodes in mask
    if mask is not None:
        metric_entry_vals = metric_entry_vals[
            ..., mask, :
        ]  # (..., N', d_state)

    # Optionally reduce last two dimensions
    if average_grid:  # Reduce grid first
        metric_entry_vals = torch.mean(
            metric_entry_vals, dim=-2
        )  # (..., d_state)
    if sum_vars:  # Reduce vars second
        metric_entry_vals = torch.sum(
            metric_entry_vals, dim=-1
        )  # (..., N) or (...,)

    return metric_entry_vals


def wmse(pred, target, pred_std, mask=None, average_grid=True, sum_vars=True):
    """
    Weighted Mean Squared Error

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    entry_mse = torch.nn.functional.mse_loss(
        pred, target, reduction="none"
    )  # (..., N, d_state)
    entry_mse_weighted = entry_mse / (pred_std**2)  # (..., N, d_state)

    return mask_and_reduce_metric(
        entry_mse_weighted,
        mask=mask,
        average_grid=average_grid,
        sum_vars=sum_vars,
    )


def advection(pred, target, state, mask=None, average_grid=True, sum_vars=True):
    """
    Mean advection of prediction based on difference between pred and target and pred and state.
    """
    diff_t = torch.abs(pred - target)
    diff_s = torch.abs(pred - state)
    entry_advection = diff_s / diff_t # >1 indicates advection might be present

    return mask_and_reduce_metric(
        entry_advection,
        mask=mask,
        average_grid=average_grid,
        sum_vars=sum_vars,
    )


def mse(pred, target, pred_std, mask=None, average_grid=True, sum_vars=True):
    """
    (Unweighted) Mean Squared Error

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    if pred_std is None:
        pred_std = torch.ones_like(pred)

    # Replace pred_std with constant ones
    return wmse(
        pred, target, torch.ones_like(pred_std), mask, average_grid, sum_vars
    )


def wmae(pred, target, pred_std, mask=None, average_grid=True, sum_vars=True):
    """
    Weighted Mean Absolute Error

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    entry_mae = torch.nn.functional.l1_loss(
        pred, target, reduction="none"
    )  # (..., N, d_state)
    entry_mae_weighted = entry_mae / pred_std  # (..., N, d_state)

    return mask_and_reduce_metric(
        entry_mae_weighted,
        mask=mask,
        average_grid=average_grid,
        sum_vars=sum_vars,
    )


def mae(pred, target, pred_std, mask=None, average_grid=True, sum_vars=True):
    """
    (Unweighted) Mean Absolute Error

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    if pred_std is None:
        pred_std = torch.ones_like(pred)

    # Replace pred_std with constant ones
    return wmae(
        pred, target, torch.ones_like(pred_std), mask, average_grid, sum_vars
    )


def nll(pred, target, pred_std, mask=None, average_grid=True, sum_vars=True):
    """
    Negative Log Likelihood loss, for isotropic Gaussian likelihood

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    # Broadcast pred_std if shaped (d_state,), done internally in Normal class
    dist = torch.distributions.Normal(pred, pred_std)  # (..., N, d_state)
    entry_nll = -dist.log_prob(target)  # (..., N, d_state)

    return mask_and_reduce_metric(
        entry_nll, mask=mask, average_grid=average_grid, sum_vars=sum_vars
    )


def crps_gauss(
    pred, target, pred_std, mask=None, average_grid=True, sum_vars=True
):
    """
    (Negative) Continuous Ranked Probability Score (CRPS)
    Closed-form expression based on Gaussian predictive distribution

    (...,) is any number of batch dimensions, potentially different
            but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    pred_std: (..., N, d_state) or (d_state,), predicted std.-dev.
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    std_normal = torch.distributions.Normal(
        torch.zeros((), device=pred.device), torch.ones((), device=pred.device)
    )
    target_standard = (target - pred) / pred_std  # (..., N, d_state)

    entry_crps = -pred_std * (
        torch.pi ** (-0.5)
        - 2 * torch.exp(std_normal.log_prob(target_standard))
        - target_standard * (2 * std_normal.cdf(target_standard) - 1)
    )  # (..., N, d_state)

    return mask_and_reduce_metric(
        entry_crps, mask=mask, average_grid=average_grid, sum_vars=sum_vars
    )


def crps_quantile(
    pred, target, pred_quantiles, mask=None, average_grid=True, sum_vars=True
):
    """
    Quantile-based CRPS (Mean Pinball Loss)

    (...,) is any number of batch dimensions, potentially different
            but broadcastable
    pred: (..., N, d_state), prediction (mean, ignored for this metric)
    target: (..., N, d_state), target
    pred_quantiles: (..., N, d_state, n_quantiles), predicted quantiles
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (...,), (..., d_state), (..., N), (..., N, d_state),
    depending on reduction arguments.
    """
    n_quantiles = pred_quantiles.shape[-1]
    # equally spaced quantiles: 1/(n+1), 2/(n+1), ..., n/(n+1)
    quantiles = torch.linspace(
        1 / (n_quantiles + 1),
        n_quantiles / (n_quantiles + 1),
        n_quantiles,
        device=pred.device,
    )

    # pred_quantiles: (..., N, d_state, n_quantiles)
    # target: (..., N, d_state) -> (..., N, d_state, 1)
    errors = target.unsqueeze(-1) - pred_quantiles
    pinball_loss = torch.max(
        quantiles * errors, (quantiles - 1) * errors
    )  # (..., N, d_state, n_quantiles)

    # Average over quantiles
    entry_crps = 2 * torch.mean(
        pinball_loss, dim=-1
    )  # (..., N, d_state). Factor 2 for scaling

    return mask_and_reduce_metric(
        entry_crps, mask=mask, average_grid=average_grid, sum_vars=sum_vars
    )


def gated_mse(
    pred, target, gate_logits, mask=None, average_grid=True, sum_vars=True
):
    """
    MSE loss with a gating component for specific features.
    gate_logits: (..., N, num_gated)
    """
    # This is currently handled directly in training_step in ARModel
    # to allow for proper integration with existing loss functions and
    # standardization stats.
    return mse(pred, target, gate_logits, mask, average_grid, sum_vars)


def fair_crps(
    pred, target, pred_std, mask=None, average_grid=True, sum_vars=True
):
    """
    Fair (unbiased w.r.t. ensemble size) Continuous Ranked Probability Score
    of an ensemble, weighted per variable like wMAE (Ferro 2014, Leutbecher
    2019):

        CRPS_fair = 1/M sum_i |x_i - y|
                    - 1/(2 M (M-1)) sum_{i != j} |x_i - x_j|

    With M = 1 (no member dimension) this reduces to the weighted MAE.

    pred: (B, M, ..., N, d_state) ensemble prediction with members in dim 1,
        or (B, ..., N, d_state) for a single member
    target: (B, ..., N, d_state), target
    pred_std: (d_state,) per-variable std.-dev. used for weighting
    mask: (N,), boolean mask describing which grid nodes to use in metric
    average_grid: boolean, if grid dimension -2 should be reduced (mean over N)
    sum_vars: boolean, if variable dimension -1 should be reduced (sum
        over d_state)

    Returns:
    metric_val: One of (B, ...), (B, ..., d_state), (B, ..., N),
    (B, ..., N, d_state), depending on reduction arguments.
    """
    if pred.dim() == target.dim():
        pred = pred.unsqueeze(1)
    num_members = pred.shape[1]

    skill = torch.mean(torch.abs(pred - target.unsqueeze(1)), dim=1)
    if num_members > 1:
        # sum over unordered pairs i < j, each pair appears twice in i != j
        spread = sum(
            torch.abs(pred[:, i] - pred[:, j])
            for i in range(num_members)
            for j in range(i + 1, num_members)
        ) / (num_members * (num_members - 1))
        entry_crps = skill - spread
    else:
        entry_crps = skill

    return mask_and_reduce_metric(
        entry_crps / pred_std,
        mask=mask,
        average_grid=average_grid,
        sum_vars=sum_vars,
    )


def tile_indices(lonlat, tile_km, offset_frac=0.0, min_fill=0.5):
    """
    Assign grid cells to square tiles of side tile_km, for coarse-graining.
    Uses a local equirectangular projection around the domain centre, which
    is accurate enough for limited-area domains of a few hundred km.

    lonlat: (N, 2) cell longitudes and latitudes in degrees
    tile_km: side length of the tiles in km
    offset_frac: shift of the tile grid, as fraction of tile_km
    min_fill: tiles with fewer cells than this fraction of the fullest tile
        (cut by the domain edge) are left out

    Returns:
    index: (N,) tile index of each cell, -1 for cells in left-out tiles
    num_tiles: number of kept tiles
    """
    lonlat = lonlat.double()
    lat0 = torch.deg2rad(lonlat[:, 1].mean())
    km_per_deg = 6371.0 * torch.pi / 180.0
    x = (lonlat[:, 0] - lonlat[:, 0].min()) * km_per_deg * torch.cos(lat0)
    y = (lonlat[:, 1] - lonlat[:, 1].min()) * km_per_deg
    ix = torch.floor(x / tile_km + offset_frac).long()
    iy = torch.floor(y / tile_km + offset_frac).long()
    _, index, counts = torch.unique(
        ix * (int(iy.max()) + 1) + iy, return_inverse=True, return_counts=True
    )
    keep = counts >= min_fill * counts.max()
    new_id = torch.full_like(counts, -1)
    new_id[keep] = torch.arange(int(keep.sum()), device=counts.device)
    return new_id[index], int(keep.sum())


def coarse_grain(field, index, num_tiles):
    """
    Average a field over tiles.

    field: (..., N, d), in any dtype, averaged in float32
    index: (N,) tile index per cell from tile_indices, -1 = left out
    num_tiles: number of tiles

    Returns:
    (..., num_tiles, d)
    """
    keep = index >= 0
    field = field[..., keep, :].float()
    index = index[keep]
    summed = torch.zeros(
        *field.shape[:-2], num_tiles, field.shape[-1], device=field.device
    ).index_add_(-2, index, field)
    counts = torch.bincount(index, minlength=num_tiles).to(summed.dtype)
    return summed / counts[:, None]


def small_scale_amplitude_error(pred, target, pred_std, inner, region):
    """
    Mismatch of the small-scale amplitude of each prediction (member) and
    the target. The small-scale part of a field is its deviation from the
    mean over the inner tile of each cell; its amplitude is the RMS of that
    part over each (larger) region tile. Unlike the CRPS, this penalizes too
    much small-scale variability (e.g. grid-scale noise) as well as too
    little (blurring), regardless of where within a region it sits.

    pred: (B, M, ..., N, d) ensemble with members in dim 1, or (B, ..., N, d)
    target: (B, ..., N, d)
    pred_std: (d,) per-variable std.-dev. used for weighting
    inner: (index, num_tiles) from tile_indices, e.g. 1 km tiles
    region: (index, num_tiles) from tile_indices, e.g. 8 km tiles

    Returns:
    error: (B, ...) mean over members and regions of
        |amplitude_pred - amplitude_target| / pred_std, summed over d
    ratio: (d,) mean amplitude of the prediction over that of the target
        (diagnostic, no gradient)
    """
    inner_index, num_inner = inner
    region_index, num_region = region
    keep = (inner_index >= 0) & (region_index >= 0)

    def amplitude(field):
        means = coarse_grain(field, inner_index, num_inner)
        anomaly = field[..., keep, :].float() - means[..., inner_index[keep], :]
        variance = coarse_grain(anomaly**2, region_index[keep], num_region)
        return torch.sqrt(variance + 1e-12)  # (..., num_region, d)

    amp_target = amplitude(target)
    amp_pred = amplitude(pred)
    if pred.dim() > target.dim():
        amp_target_b = amp_target.unsqueeze(1)
    else:
        amp_target_b = amp_target
    error = torch.abs(amp_pred - amp_target_b) / pred_std
    if pred.dim() > target.dim():
        error = error.mean(dim=1)
    error = error.mean(dim=-2).sum(dim=-1)
    with torch.no_grad():
        reduce_dims = tuple(range(amp_target.dim() - 1))
        ratio = amp_pred.mean(dim=tuple(range(amp_pred.dim() - 1))) / (
            amp_target.mean(dim=reduce_dims)
        )
    return error, ratio


def ensemble_spread(pred, mask=None, average_grid=True, sum_vars=False):
    """
    Ensemble variance (unbiased, over members in dim 1), averaged as
    requested. sqrt of the grid mean is the spread to compare to the RMSE of
    the ensemble mean (times sqrt((M+1)/M) for a finite ensemble).

    pred: (B, M, ..., N, d_state)
    Returns: (B, ..., d_state) for the default reductions
    """
    return mask_and_reduce_metric(
        torch.var(pred, dim=1, unbiased=True),
        mask=mask,
        average_grid=average_grid,
        sum_vars=sum_vars,
    )


def sorted_mse(pred, target, mask=None):
    """
    MSE between the sorted values over the grid, i.e. the squared
    2-Wasserstein distance between the spatial distributions of prediction
    and target. Penalizes mismatching quantiles (e.g. missing tails) without
    regard to where in the domain the values are located. Never larger than
    the MSE.

    (...,) is any number of batch dimensions, potentially different
        but broadcastable
    pred: (..., N, d_state), prediction
    target: (..., N, d_state), target
    mask: (N,), boolean mask describing which grid nodes to use

    Returns:
    metric_val: (..., d_state)
    """
    if mask is not None:
        pred = pred[..., mask, :]
        target = target[..., mask, :]

    # Sort in full precision, bf16 would collapse neighbouring quantiles
    pred_sorted = torch.sort(pred.float(), dim=-2).values
    target_sorted = torch.sort(target.float(), dim=-2).values
    return torch.mean((pred_sorted - target_sorted) ** 2, dim=-2)


DEFINED_METRICS = {
    "mse": mse,
    "mae": mae,
    "wmse": wmse,
    "wmae": wmae,
    "nll": nll,
    "crps_gauss": crps_gauss,
    "crps_quantile": crps_quantile,
    "fair_crps": fair_crps,
    "gated_mse": gated_mse,
}
