# Standard library
import os
import pickle
import warnings
from typing import List, Union

# Third-party
import matplotlib.pyplot as plt
import numcodecs
import numpy as np
import pytorch_lightning as pl
import torch
import xarray as xr
from loguru import logger

# Local
from .. import metrics, vis
from ..config import NeuralLAMConfig
from ..datastore import BaseDatastore
from ..datastore.base import BaseRegularGridDatastore
from ..loss_weighting import get_state_feature_weighting
from ..weather_dataset import WeatherDataset


class ARModel(pl.LightningModule):
    """
    Generic auto-regressive weather model.
    Abstract class that can be extended.
    """

    # pylint: disable=arguments-differ
    # Disable to override args/kwargs from superclass

    def __init__(
        self,
        args,
        config: NeuralLAMConfig,
        datastore: BaseDatastore,
        datastore_boundary: Union[BaseDatastore, None],
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["datastore"])
        self.args = args
        self._datastore = datastore
        num_state_vars = datastore.get_num_data_vars(category="state")
        num_forcing_vars = datastore.get_num_data_vars(category="forcing")

        num_past_forcing_steps = args.num_past_forcing_steps
        num_future_forcing_steps = args.num_future_forcing_steps

        # Load static features for interior
        da_static_features = datastore.get_dataarray(
            category="static", split=None, standardize=True
        )
        self.register_buffer(
            "interior_static_features",
            torch.tensor(da_static_features.values, dtype=torch.float32),
            persistent=False,
        )

        # Load stats for rescaling and weights
        da_state_stats = datastore.get_standardization_dataarray(
            category="state"
        )
        state_stats = {
            "state_mean": torch.tensor(
                da_state_stats.state_mean.values, dtype=torch.float32
            ),
            "state_std": torch.tensor(
                da_state_stats.state_std.values, dtype=torch.float32
            ),
            # Change stats below to be for diff of standardized variables
            "diff_mean": torch.tensor(
                da_state_stats.state_diff_mean.values
                / da_state_stats.state_std.values,
                dtype=torch.float32,
            ),
            "diff_std": torch.tensor(
                da_state_stats.state_diff_std.values
                / da_state_stats.state_std.values,
                dtype=torch.float32,
            ),
        }

        for key, val in state_stats.items():
            self.register_buffer(key, val, persistent=False)

        state_feature_weights = get_state_feature_weighting(
            config=config, datastore=datastore
        )
        self.feature_weights = torch.tensor(
            state_feature_weights, dtype=torch.float32
        )

        # Double grid output dim. to also output std.-dev.
        self.output_std = bool(args.output_std)
        self.num_quantiles = int(args.num_quantiles)
        if self.output_std:
            # Pred. dim. in grid cell
            self.grid_output_dim = 2 * num_state_vars
        elif self.num_quantiles > 0:
            # Pred. dim. in grid cell
            self.grid_output_dim = self.num_quantiles * num_state_vars
        else:
            # Pred. dim. in grid cell
            self.grid_output_dim = num_state_vars
            # Store constant per-variable std.-dev. weighting
            # NOTE that this is the inverse of the multiplicative weighting
            # in wMSE/wMAE
            self.register_buffer(
                "per_var_std",
                self.diff_std / torch.sqrt(self.feature_weights),
                persistent=False,
            )

        # interior from data + static
        (
            self.num_interior_nodes,
            interior_static_dim,
        ) = self.interior_static_features.shape
        self.num_total_grid_nodes = self.num_interior_nodes
        self.interior_dim = (
            2 * self.grid_output_dim
            + interior_static_dim
            + num_forcing_vars
            * (num_past_forcing_steps + num_future_forcing_steps + 1)
        )
        # Synthetic transport task: displacement as two forcing channels
        if getattr(args, "synthetic_shift", None) is not None:
            self.interior_dim += 2

        # If datastore_boundary is given, the model is forced from the boundary
        self.boundary_forced = datastore_boundary is not None

        if self.boundary_forced:
            # Load static features for boundary
            da_boundary_static_features = datastore_boundary.get_dataarray(
                category="static", split=None, standardize=True
            )
            self.register_buffer(
                "boundary_static_features",
                torch.tensor(
                    da_boundary_static_features.values, dtype=torch.float32
                ),
                persistent=False,
            )

            # Compute dimensionalities (e.g. to instantiate MLPs)
            (
                self.num_boundary_nodes,
                boundary_static_dim,
            ) = self.boundary_static_features.shape

            # Compute boundary input dim separately
            num_boundary_forcing_vars = datastore_boundary.get_num_data_vars(
                category="forcing"
            )

            # Dimensionality of encoded time deltas
            self.time_delta_enc_dim = (
                args.hidden_dim
                if args.time_delta_enc_dim is None
                else args.time_delta_enc_dim
            )
            assert self.time_delta_enc_dim % 2 == 0, (
                "Number of dimensions to use for time delta encoding must be "
                "even (sin and cos)"
            )

            num_past_boundary_steps = args.num_past_boundary_steps
            num_future_boundary_steps = args.num_future_boundary_steps
            self.boundary_dim = (
                boundary_static_dim
                # Time delta counts as one additional forcing_feature
                + (num_boundary_forcing_vars + self.time_delta_enc_dim)
                * (num_past_boundary_steps + num_future_boundary_steps + 1)
            )
            # How many of the last boundary forcing dims contain time-deltas
            self.boundary_time_delta_dims = (
                num_past_boundary_steps + num_future_boundary_steps + 1
            )

            self.num_total_grid_nodes += self.num_boundary_nodes

        # Instantiate loss function
        self.loss = metrics.get_metric(args.loss)
        # Number of members unrolled per sample in training and validation
        # (test always unrolls a single member, chosen by the seed)
        self.ensemble_size = int(getattr(args, "ensemble_size", 1))
        # Optional fair CRPS terms on tile means (multi-scale CRPS)
        self.crps_tile_km = list(getattr(args, "crps_tile_km", None) or [])
        tile_weights = getattr(args, "crps_tile_weights", None)
        self.crps_tile_weights = (
            list(tile_weights)
            if tile_weights
            else [1.0] * len(self.crps_tile_km)
        )
        self.crps_cell_weight = float(getattr(args, "crps_cell_weight", 1.0))
        # Optional penalty on the small-scale amplitude of each member
        self.small_scale_weight = float(
            getattr(args, "small_scale_weight", 0.0)
        )
        self.small_scale_tiles_km = list(
            getattr(args, "small_scale_tiles_km", None) or [1.0, 8.0]
        )
        self._tile_cache = {}

        # Optional quantile matching term added to the loss
        qm_weights = config.training.quantile_matching.weights
        state_feature_names = datastore.get_vars_names(category="state")
        unknown_qm_features = set(qm_weights) - set(state_feature_names)
        if unknown_qm_features:
            raise ValueError(
                f"Quantile matching weights given for {unknown_qm_features}, "
                f"which are not state features ({state_feature_names})"
            )
        self.qm_feature_names = list(qm_weights)
        self.register_buffer(
            "qm_indices",
            torch.tensor(
                [state_feature_names.index(n) for n in qm_weights],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "qm_weights",
            torch.tensor(list(qm_weights.values()), dtype=torch.float32),
            persistent=False,
        )
        # Scale the term like the wmse term of the same feature, so that the
        # weight is relative to that feature's own loss term
        if args.loss == "wmse" and hasattr(self, "per_var_std"):
            qm_scale = 1.0 / self.per_var_std[self.qm_indices] ** 2
        else:
            qm_scale = torch.ones(len(qm_weights))
        self.register_buffer("qm_scale", qm_scale, persistent=False)

        self.val_metrics = {
            "mse": [],
        }
        self.test_metrics = {
            "mse": [],
            "mae": [],
        }
        if self.output_std:
            self.test_metrics["output_std"] = []  # Treat as metric

        # For example plotting
        self.n_example_pred = args.n_example_pred
        self.plotted_examples = 0

        # For storing spatial loss maps during evaluation
        self.spatial_loss_maps = []

        # Set if grad checkpointing function should be used during rollout
        if args.grad_checkpointing:
            # Perform gradient checkpointing at each unrolling step
            self.unroll_ckpt_func = (
                lambda f, *args: torch.utils.checkpoint.checkpoint(
                    f, *args, use_reentrant=False
                )
            )
        else:
            self.unroll_ckpt_func = lambda f, *args: f(*args)

        # Store step length (h), taking subsampling into account
        self.step_length = datastore.step_length

        # Make WeatherDataset:s for being able to make tensor into xr.DA
        # Note: Unclear if it is actually necessary to make one per split?
        # TODO: creating an instance of WeatherDataset here on is
        # not how this should be done but whether WeatherDataset should be
        # provided to ARModel or where to put plotting still needs discussion
        self.wds_for_da = {
            split: WeatherDataset(
                datastore=self._datastore,
                datastore_boundary=None,
                split=split,
            )
            for split in ("train", "val", "test")
        }

        # Which variables to plot during eval
        self.plot_vars = args.plot_vars
        for var in self.plot_vars:
            assert var in self._datastore.get_vars_names(
                "state"
            ), f"Can not plot variable {var}: not in datastore"

    def _create_dataarray_from_tensor(
        self,
        tensor: torch.Tensor,
        time: Union[int, List[int]],
        split: str,
        category: str,
    ) -> xr.DataArray:
        """
        Create an `xr.DataArray` from a tensor, with the correct dimensions and
        coordinates to match the datastore used by the model. This function in
        in effect is the inverse of what is returned by
        `WeatherDataset.__getitem__`.

        Parameters
        ----------
        tensor : torch.Tensor
            The tensor to convert to a `xr.DataArray` with dimensions [time,
            grid_index, feature]. The tensor will be copied to the CPU if it is
            not already there.
        time : Union[int,List[int]]
            The time index or indices for the data, given as integers or a list
            of integers representing epoch time in nanoseconds. The ints will be
            copied to the CPU memory if they are not already there.
        split : str
            The split of the data, either 'train', 'val', or 'test'
        category : str
            The category of the data, either 'state' or 'forcing'
        """
        # Move to CPU if on GPU
        time = time.detach().cpu()
        time = np.array(time, dtype="datetime64[ns]")

        tensor = tensor.detach().cpu()
        weather_dataset = self.wds_for_da[split]
        da = weather_dataset.create_dataarray_from_tensor(
            tensor=tensor, time=time, category=category
        )
        return da

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(), lr=self.args.lr, betas=(0.9, 0.95)
        )
        scheduler1 = torch.optim.lr_scheduler.LinearLR(
            opt,
            total_iters=10
        )
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=self.args.epochs,
            eta_min=self.args.min_lr if hasattr(self.args, "min_lr") else 0.0,
        )
        scheduler3 = torch.optim.lr_scheduler.ConstantLR(
            opt,
            factor=1,
            total_iters=0,
        )
        scheduler = torch.optim.lr_scheduler.ChainedScheduler([scheduler1,scheduler2], optimizer=opt)
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 700,
            },
        }

    def on_train_start(self):
        # Resuming restores T_max of the original run; extend it to --epochs.
        for config in self.trainer.lr_scheduler_configs:
            chained = config.scheduler
            for sched in getattr(chained, "_schedulers", [chained]):
                if isinstance(
                    sched, torch.optim.lr_scheduler.CosineAnnealingLR
                ) and sched.T_max != self.args.epochs:
                    logger.info(
                        f"Setting cosine T_max {sched.T_max} -> "
                        f"{self.args.epochs}"
                    )
                    sched.T_max = self.args.epochs

    def quantile_matching_loss(self, prediction, target):
        """
        Weighted quantile matching term for the configured state features

        prediction, target: (B, pred_steps, num_interior_nodes, d_f)

        Returns:
        qm_loss: (B, pred_steps), weighted sum over configured features,
            scaled like the wmse term of each feature when using wmse
        qm_per_feature: (B, pred_steps, n_qm), unweighted sorted MSE
        """
        qm_per_feature = metrics.sorted_mse(
            prediction[..., self.qm_indices], target[..., self.qm_indices]
        )
        qm_loss = torch.sum(
            qm_per_feature * self.qm_scale * self.qm_weights, dim=-1
        )
        return qm_loss, qm_per_feature

    @staticmethod
    def expand_to_batch(x, batch_size):
        """
        Expand tensor with initial batch dimension
        """
        return x.unsqueeze(0).expand(batch_size, -1, -1)

    def predict_step(
        self, prev_state, prev_prev_state, forcing, boundary_forcing, disp=None
    ):
        """
        Step state one step ahead using prediction model, X_{t-1}, X_t -> X_t+1
        prev_state: (B, num_interior_nodes, feature_dim), X_t
        prev_prev_state: (B, num_interior_nodes, feature_dim), X_{t-1}
        forcing: (B, num_interior_nodes, forcing_dim)
        boundary_forcing: (B, num_boundary_nodes, boundary_forcing_dim)
        disp: (B, num_interior_nodes, 2) or None, displacement for models
            that advect (from rollout_displacement)
        """
        raise NotImplementedError("No prediction step implemented")

    def rollout_displacement(self, init_states, boundary_forcing):
        """
        Displacement kept over the whole rollout, (B, num_interior_nodes, 2),
        or None (the default: none, or estimated at each step).
        init_states: (B, 2, num_interior_nodes, d_f)
        boundary_forcing: (B, num_boundary_nodes, d_boundary_f) of the first
            step, or None
        """
        return None

    def unroll_prediction(
        self, init_states, forcing, boundary_forcing, num_chunks=1
    ):
        """
        Roll out prediction taking multiple autoregressive steps with model
        init_states: (B, 2, num_interior_nodes, d_f)
        forcing: (B, pred_steps, num_interior_nodes, d_static_f)
        boundary_forcing: (B, pred_steps, num_boundary_nodes, d_boundary_f)
        num_chunks: split the batch into this many chunks within each step,
            each with its own checkpoint, so that with gradient checkpointing
            the recomputation in the backward pass only holds the activations
            of one chunk (e.g. one ensemble member) at a time
        """
        if num_chunks > 1:
            return self._unroll_prediction_chunked(
                init_states, forcing, boundary_forcing, num_chunks
            )
        prev_prev_state = init_states[:, 0]
        prev_state = init_states[:, 1]
        prediction_list = []
        pred_std_list = []
        pred_steps = forcing.shape[1]
        disp = self.rollout_displacement(
            init_states,
            boundary_forcing[:, 0] if self.boundary_forced else None,
        )
        extra = () if disp is None else (disp,)

        for i in range(pred_steps):
            forcing_step = forcing[:, i]

            if self.boundary_forced:
                boundary_forcing_step = boundary_forcing[:, i]
            else:
                boundary_forcing_step = None

            pred_state, pred_std = self.unroll_ckpt_func(
                self.predict_step,
                prev_state,
                prev_prev_state,
                forcing_step,
                boundary_forcing_step,
                *extra,
            )
            # state: (B, num_interior_nodes, d_f)
            # pred_std: (B, num_interior_nodes, d_f) or None

            prediction_list.append(pred_state)

            if pred_std is not None:
                pred_std_list.append(pred_std)

            # Update conditioning states
            prev_prev_state = prev_state
            prev_state = pred_state

        prediction = torch.stack(
            prediction_list, dim=1
        )  # (B, pred_steps, num_interior_nodes, d_f)
        if len(pred_std_list) == pred_steps:
            pred_std = torch.stack(
                pred_std_list, dim=1
            )  # (B, pred_steps, num_interior_nodes, ...)
        else:
            pred_std = self.per_var_std  # (d_f,)

        return prediction, pred_std

    def _unroll_prediction_chunked(
        self, init_states, forcing, boundary_forcing, num_chunks
    ):
        """
        As unroll_prediction, but each step is applied to num_chunks chunks
        of the batch separately. Only for deterministic-output models
        (no output_std/quantiles/gates), as used for ensemble training.
        """
        chunk = lambda x: (  # noqa: E731
            torch.chunk(x, num_chunks, dim=0)
            if x is not None
            else [None] * num_chunks
        )
        prev_prev = list(chunk(init_states[:, 0]))
        prev = list(chunk(init_states[:, 1]))
        disp = self.rollout_displacement(
            init_states,
            boundary_forcing[:, 0] if self.boundary_forced else None,
        )
        disp = chunk(disp)
        prediction_list = []
        for i in range(forcing.shape[1]):
            forcing_step = chunk(forcing[:, i])
            boundary_step = chunk(
                boundary_forcing[:, i] if self.boundary_forced else None
            )
            new = []
            for c in range(num_chunks):
                pred_state, pred_std = self.unroll_ckpt_func(
                    self.predict_step,
                    prev[c],
                    prev_prev[c],
                    forcing_step[c],
                    boundary_step[c],
                    *(() if disp[c] is None else (disp[c],)),
                )
                if pred_std is not None:
                    raise NotImplementedError(
                        "Chunked unrolling only supports models without "
                        "predicted std., quantiles or gates"
                    )
                new.append(pred_state)
            prediction_list.append(torch.cat(new, dim=0))
            prev_prev, prev = prev, new

        prediction = torch.stack(
            prediction_list, dim=1
        )  # (B, pred_steps, num_interior_nodes, d_f)
        return prediction, self.per_var_std

    def _sync2skip(self, flag_skip):
        # see below:
        # https://github.com/Lightning-AI/lightning/issues/5243#issuecomment-1552650013
        # gathering a tensor across all workers and then reduce it using or
        world_size = torch.distributed.get_world_size()
        torch.distributed.barrier()
        # now gather
        result = [torch.zeros_like(flag_skip) for _ in range(world_size)]
        torch.distributed.all_gather(result, flag_skip)
        any_invalid = torch.sum(torch.stack(result)).bool().item()
        return any_invalid

    def _check_nan_inf_loss(self, loss, batch_id=None):
        mask_nan_inf = torch.logical_or(
            torch.isnan(loss), ~torch.isfinite(loss)
        )
        logger.warning(f"loss has nans: {mask_nan_inf}")
        if torch.any(mask_nan_inf):
            # if any is invalid then we must flag this to all DDP processes
            flag_skip = torch.ones((), device=loss.device, dtype=torch.bool)
        else:
            flag_skip = torch.zeros((), device=loss.device, dtype=torch.bool)

        # sub-optimal but will do, till they fix it in
        # https://github.com/Lightning-AI/lightning/issues/5243#issuecomment-1552650013
        any_invalid = self._sync2skip(flag_skip)
        if any_invalid:
            if self.nan_countdown >= 100:
                raise RuntimeError(
                    "Too many NaNs loss iterations encountered, stopping!"
                )
            logger.warning(
                f"NaN loss in batch {batch_id} of epoch {self.current_epoch}, "
                f"skipping the whole batch across all workers."
            )
            self.nan_countdown += 1
        else:
            # reset counter
            self.nan_countdown = 1

        return any_invalid

    def common_step(self, batch, num_members=1):
        """
        Predict on a single batch represented as a dictionary containing:
        - init_states: (B, 2, num_grid_nodes, d_features)
        - target_states: (B, pred_steps, num_grid_nodes, d_features)
        - forcing_features: (B, pred_steps, num_grid_nodes, d_forcing)
        - batch_times: (B, pred_steps), times corresponding to each target step
        - graph: graph data (for all subgraphs, g2m, m2m and m2g) comprised of
          adjacency lists, static edge features, static node features

        num_members: number of ensemble members to unroll from each sample.
        If > 1, the returned prediction has shape
        (B, num_members, pred_steps, num_interior_nodes, d_f)
        """
        if not isinstance(batch, dict):
            raise TypeError(
                "ARModel expected batches collated as dictionaries but "
                f"received {type(batch)}."
            )

        required_keys = [
            "init_states",
            "target_states",
            "forcing",
            "boundary_forcing",
            "batch_times",
            "graph",
        ]
        missing_keys = [key for key in required_keys if key not in batch]
        if missing_keys:
            raise KeyError(
                f"ARModel batches missing required keys: {missing_keys}"
            )

        graph = batch["graph"]
        if graph is None:
            raise ValueError("Graph data is required for ARModel batches.")

        if hasattr(self, "set_graph"):
            self.set_graph(graph)

        init_states = batch["init_states"]
        target_states = batch["target_states"]
        forcing = batch["forcing"]
        boundary_forcing = batch["boundary_forcing"]
        batch_times = batch["batch_times"]

        if num_members > 1:
            if (
                self.output_std
                or self.num_quantiles > 0
                or self.qm_indices.numel() > 0
                or (
                    hasattr(self, "gated_indices")
                    and self.gated_indices.numel() > 0
                )
            ):
                raise NotImplementedError(
                    "Ensemble training is not implemented together with "
                    "output_std, quantiles, quantile matching or gating"
                )
            # Members of a sample are consecutive along the batch dim.
            init_states = init_states.repeat_interleave(num_members, dim=0)
            forcing = forcing.repeat_interleave(num_members, dim=0)
            if boundary_forcing is not None:
                boundary_forcing = boundary_forcing.repeat_interleave(
                    num_members, dim=0
                )

        prediction, pred_std = self.unroll_prediction(
            init_states,
            forcing,
            boundary_forcing,
            # B*M rows in M separately checkpointed chunks of B rows, so the
            # backward recomputation holds as much as without ensemble
            num_chunks=(
                num_members
                if num_members > 1 and self.args.grad_checkpointing
                else 1
            ),
        )  # (B, pred_steps, num_interior_nodes, d_f)

        if num_members > 1:
            prediction = prediction.view(
                -1, num_members, *prediction.shape[1:]
            )  # (B, M, pred_steps, num_interior_nodes, d_f)
        # prediction: (B, pred_steps, num_interior_nodes, d_f)
        # pred_std: (B, pred_steps, num_interior_nodes, d_f) OR
        #           (B, pred_steps, num_interior_nodes, d_f, n_quantiles) OR
        #           (d_f,)

        return prediction, target_states, pred_std, batch_times

    def _tiles(self, num_cells, device, km, offset=0.0):
        """
        Tile indices (index, num_tiles) of the cells of the current domain for
        tiles of km side length, shifted by offset (fraction of a tile).
        Cached per domain.
        """
        lonlat = getattr(self, "current_interior_lonlat", None)
        if lonlat is None:
            lonlat = torch.tensor(
                self._datastore.get_xy(category="state", stacked=True)
            )
        if lonlat.shape[0] != num_cells:
            raise ValueError(
                f"Got {lonlat.shape[0]} cell coordinates for a prediction "
                f"on {num_cells} cells"
            )
        key = (
            num_cells,
            float(lonlat[0, 0]),
            float(lonlat[-1, 1]),
            km,
            offset,
        )
        if key not in self._tile_cache:
            self._tile_cache[key] = metrics.tile_indices(
                lonlat.to(device), km, offset_frac=offset
            )
        return self._tile_cache[key]

    def compute_loss(self, prediction, target, pred_std):
        """
        Training/validation loss: self.loss (weighted by crps_cell_weight),
        plus
        - with crps_tile_km the weighted fair CRPS of the tile means for each
          tile size (two tile grids shifted by half a tile),
        - with small_scale_weight > 0 the weighted small-scale amplitude
          penalty (metrics.small_scale_amplitude_error).

        Returns:
        loss_val: (B, pred_steps)
        log_terms: {name: tensor} unweighted extra terms and diagnostics, to
            be averaged for logging
        """
        loss_val = self.crps_cell_weight * self.loss(
            prediction, target, pred_std
        )
        log_terms = {}
        num_cells, device = target.shape[-2], target.device
        for km, weight in zip(self.crps_tile_km, self.crps_tile_weights):
            grids = [
                self._tiles(num_cells, device, km, offset)
                for offset in (0.0, 0.5)
            ]
            term = sum(
                metrics.fair_crps(
                    metrics.coarse_grain(prediction, index, num_tiles),
                    metrics.coarse_grain(target, index, num_tiles),
                    pred_std,
                )
                for index, num_tiles in grids
            ) / len(grids)
            log_terms[f"crps_tile{km:g}km"] = term
            loss_val = loss_val + weight * term
        if self.small_scale_weight > 0:
            inner_km, region_km = self.small_scale_tiles_km
            term, ratio = metrics.small_scale_amplitude_error(
                prediction,
                target,
                pred_std,
                self._tiles(num_cells, device, inner_km),
                self._tiles(num_cells, device, region_km),
            )
            log_terms["small_scale"] = term
            for i, v in enumerate(self._datastore.get_vars_names("state")):
                log_terms[f"small_scale_ratio_{v}"] = ratio[..., i]
            loss_val = loss_val + self.small_scale_weight * term
        return loss_val, log_terms

    def tile_log_dict(self, log_terms, prefix):
        return {
            f"{prefix}_{name}": term.mean()
            for name, term in log_terms.items()
        }

    def training_step(self, batch):
        """
        Train on single batch
        """
        prediction, target, pred_std, _ = self.common_step(
            batch, num_members=self.ensemble_size
        )

        tile_terms = {}
        if hasattr(self, "gated_indices") and self.gated_indices.numel() > 0:
            # Extract gate_logits from pred_std
            # If output_std or quantiles are used, gate_logits was concatenated
            num_gated = self.gated_indices.numel()
            if self.output_std:
                # pred_std was (B, steps, N, d_f)
                # gate_logits was (B, steps, N, num_gated)
                # combined is (B, steps, N, d_f + num_gated)
                gate_logits = pred_std[..., -num_gated:]
                pred_std_for_loss = pred_std[..., :-num_gated]
            elif self.num_quantiles > 0:
                # pred_std was (B, steps, N, d_f, n_q)
                # gate_logits was expanded to (B, steps, N, num_gated, n_q)
                # combined is (B, steps, N, d_f + num_gated, n_q)
                gate_logits = pred_std[..., -num_gated:, :]
                # Use mean/median of gate_logits across quantiles if needed,
                # but for BCE we probably want just one value.
                # Assuming all quantiles for gate are the same because of expand()
                gate_logits = gate_logits[..., 0] # (B, steps, N, num_gated)
                pred_std_for_loss = pred_std[..., :-num_gated, :]
            else:
                gate_logits = pred_std
                pred_std_for_loss = None

            # Compute loss - mean over unrolled times and batch
            loss_val = self.loss(prediction, target, pred_std_for_loss)

            # We need to know which targets correspond to gated features
            gated_targets = target[..., self.gated_indices]
            # Binary target: 1 if target > 0 (or some threshold), 0 otherwise
            # But the data is standardized.
            # Usually, precipitation > 0 is the binary event.
            # If standardized, we might need the original threshold.
            # Assuming 0 in standardized space is also a reasonable threshold for now,
            # or better: use the standardization stats to find 0 in original space.
            # target = (raw - mean) / std => raw = target * std + mean
            # raw > 0 => target * std + mean > 0 => target > -mean / std
            # -mean / std is exactly what we have as 'diff_mean' / 'diff_std'?
            # No, those are for state deltas.
            # For state: self.state_mean, self.state_std

            threshold = (
                -self.state_mean[self.gated_indices]
                / self.state_std[self.gated_indices]
            )

            manual_thresholds_dict = (
                self.hparams.config.training.output_clamping.gate_thresholds
            )
            if manual_thresholds_dict:
                state_vars = self._datastore.get_vars_names(category="state")
                # Create a copy of the threshold tensor to modify
                new_threshold = threshold.clone()

                for i, idx in enumerate(self.gated_indices):
                    var_name = state_vars[idx]
                    if var_name in manual_thresholds_dict:
                        phys_threshold = manual_thresholds_dict[var_name]
                        # Standardize: (phys - mean) / std
                        new_threshold[i] = (
                            (phys_threshold - self.state_mean[idx])
                            / self.state_std[idx]
                        )
                threshold = new_threshold

            binary_targets = (gated_targets > threshold).float()

            bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                gate_logits, binary_targets, reduction="none"
            )
            # bce_loss is (B, pred_steps, N, num_gated)
            # Add to loss. We need to broadcast or sum appropriately.
            # loss_val is (B, pred_steps) if sum_vars=True in loss

            # Weight the BCE loss component.
            # The original loss is often a sum over variables.
            # We should probably sum the BCE loss over gated variables and
            # then average over N.
            bce_loss_reduced = bce_loss.sum(dim=-1).mean(
                dim=-1
            )  # (B, pred_steps)
            loss_val = loss_val + bce_loss_reduced
        else:
            # Compute loss - mean over unrolled times and batch
            loss_val, tile_terms = self.compute_loss(
                prediction, target, pred_std
            )

        qm_log_dict = {}
        if self.qm_indices.numel() > 0:
            qm_loss, qm_per_feature = self.quantile_matching_loss(
                prediction, target
            )
            loss_val = loss_val + qm_loss
            qm_log_dict = {
                f"train_qm_{v}": qm_per_feature[..., i].mean()
                for i, v in enumerate(self.qm_feature_names)
            }

        time_step_loss = torch.mean(
            loss_val,
            dim=0,
        )
        batch_loss = torch.mean(time_step_loss)

        # any_invalid = self._check_nan_inf_loss(batch_loss)
        # if any_invalid:
        #    # skip this batch altogether on all workers.
        #    return None

        # RMSE and spread logs refer to the ensemble mean
        ens_log_dict = self.ensemble_log_dict(prediction, "train")
        if self.ensemble_size > 1:
            prediction = prediction.mean(dim=1)

        entry_mses = metrics.mse(
            prediction,
            target,
            pred_std_for_loss if "pred_std_for_loss" in locals() else pred_std,
            sum_vars=False,
        )  # (B, pred_steps, d_f)

        # Compute mean RMSE for first prediction step
        mean_rmse_ar_step_1 = torch.mean(torch.sqrt(entry_mses[:, 0, :]), dim=0)

        log_dict = {
            **{
                f"train_loss_unroll{step}": time_step_loss[step - 1]
                for step in self.args.val_steps_to_log
                if step <= len(time_step_loss)
            },
            "train_mean_loss": batch_loss,
            **{
                f"train_rmse_{v}": mean_rmse_ar_step_1[i]
                for i, v in enumerate(self._datastore.get_vars_names("state"))
            },
            "train_lr": self.trainer.optimizers[0].param_groups[0]["lr"],
            **qm_log_dict,
            **ens_log_dict,
            **self.tile_log_dict(tile_terms, "train"),
        }
        # feature_names = self._datastore.get_vars_names("state")
        # t2m_feat_idx = feature_names.index("t_2m")
        # prev_state = batch['init_states'][:, 1, :, t2m_feat_idx]  # (B, 2, num_grid_nodes, d_f)
        # log_dict[f"advection_{feature_names[t2m_feat_idx]}"] = metrics.advection(
        #         prediction[:,0,:,t2m_feat_idx], target[:,0,:,t2m_feat_idx], prev_state, sum_vars=False
        # ).mean()
        self.log_dict(
            log_dict,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch["init_states"].shape[0],
        )
        return batch_loss

    def ensemble_log_dict(self, prediction, prefix):
        """
        Ensemble spread per variable at the first and last unrolled step, to
        compare with the RMSE of the ensemble mean. Empty without ensemble.

        prediction: (B, M, pred_steps, num_interior_nodes, d_f)
        """
        if self.ensemble_size <= 1:
            return {}
        # (B, pred_steps, d_f) -> mean over batch, sqrt
        spread = torch.sqrt(
            torch.mean(
                metrics.ensemble_spread(prediction.float()), dim=0
            )
        )  # (pred_steps, d_f)
        last = spread.shape[0]
        log_dict = {}
        for i, v in enumerate(self._datastore.get_vars_names("state")):
            log_dict[f"{prefix}_spread_{v}"] = spread[0, i]
            if last > 1:
                log_dict[f"{prefix}_spread_{v}_unroll{last}"] = spread[-1, i]
        return log_dict

    def all_gather_cat(self, tensor_to_gather):
        """
        Gather tensors across all ranks, and concatenate across dim. 0 (instead
        of stacking in new dim. 0)

        tensor_to_gather: (d1, d2, ...), distributed over K ranks

        returns: (K*d1, d2, ...)
        """
        return self.all_gather(tensor_to_gather).flatten(0, 1)

    # newer lightning versions requires batch_idx argument, even if unused
    # pylint: disable-next=unused-argument
    def validation_step(self, batch, batch_idx):
        """
        Run validation on single batch
        """
        prediction, target, pred_std, _ = self.common_step(
            batch, num_members=self.ensemble_size
        )

        loss_val, tile_terms = self.compute_loss(
            prediction, target, pred_std
        )

        # RMSE and spread logs refer to the ensemble mean
        ens_log_dict = self.ensemble_log_dict(prediction, "val")
        if self.ensemble_size > 1:
            prediction = prediction.mean(dim=1)

        entry_mses = metrics.mse(
            prediction,
            target,
            pred_std,
            sum_vars=False,
        )  # (B, pred_steps, d_f)

        # Compute mean RMSE for first prediction step
        mean_rmse_ar_step_1 = torch.mean(torch.sqrt(entry_mses[:, 0, :]), dim=0)
        qm_log_dict = {}
        if self.qm_indices.numel() > 0:
            qm_loss, qm_per_feature = self.quantile_matching_loss(
                prediction, target
            )
            loss_val = loss_val + qm_loss
            qm_log_dict = {
                f"val_qm_{v}": qm_per_feature[..., i].mean()
                for i, v in enumerate(self.qm_feature_names)
            }
        time_step_loss = torch.mean(loss_val, dim=0)  # (time_steps-1)
        mean_loss = torch.mean(time_step_loss)

        # any_invalid = self._check_nan_inf_loss(mean_loss, batch_idx)
        # if any_invalid:
        #    # skip this batch altogether on all workers.
        #    return None

        # Log loss per time step forward and mean
        val_log_dict = {
            **{
                f"val_loss_unroll{step}": time_step_loss[step - 1]
                for step in self.args.val_steps_to_log
                if step <= len(time_step_loss)
            },
            "val_mean_loss": mean_loss,
            **{
                f"val_rmse_{v}": mean_rmse_ar_step_1[i]
                for i, v in enumerate(self._datastore.get_vars_names("state"))
            },
            "val_lr": self.trainer.optimizers[0].param_groups[0]["lr"],
            **qm_log_dict,
            **ens_log_dict,
            **self.tile_log_dict(tile_terms, "val"),
        }
        # Use the model's immediate previous state as input to the advection baseline
        # prev_state = batch['init_states'][:, 1, :, 1]  # (B, 2, num_grid_nodes, d_f)
        # val_log_dict["advection"] = metrics.advection(
        #         prediction[:,0,:,1], target[:,0,:,1], prev_state, sum_vars=False
        # ).mean()
        self.log_dict(
            val_log_dict,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch["init_states"].shape[0],
        )

        self.val_metrics["mse"].append(entry_mses)

    def on_validation_epoch_end(self):
        """
        Compute val metrics at the end of val epoch
        """
        # Create error maps for all test metrics
        self.aggregate_and_plot_metrics(self.val_metrics, prefix="val")

        # Clear lists with validation metrics values
        for metric_list in self.val_metrics.values():
            metric_list.clear()

    def _save_predictions_to_zarr(
        self,
        batch_times: torch.Tensor,
        batch_predictions: torch.Tensor,
        batch_idx: int,
        zarr_output_path: str,
    ):
        """
        Save state predictions for single batch to zarr dataset. Will append to
        existing dataset for batch_idx > 0. Resulting dataset will contain a
        variable named `state` with coordinates (start_time,
        elapsed_forecast_duration, grid_index, state_feature).
        Parameters
        ----------
        batch_times : torch.Tensor[int]
            The times for the batch, given as epoch time in nanoseconds. Shape
            is (B, args.pred_steps) where B is the batch size and
            args.pred_steps is the number of prediction steps.
        batch_predictions : torch.Tensor[float]
            The predictions for the batch, given as (B, args.pred_steps,
            num_grid_nodes, d_f) where B is the batch size, args.pred_steps is
            the number of prediction steps, num_grid_nodes is the number of
            grid nodes, and d_f is the number of state features.
        batch_idx : int
            The index of the batch in the current epoch.
        """
        # Scale predictions back to original data scale
        batch_predictions_rescaled = (
            batch_predictions * self.state_std + self.state_mean
        )

        # Convert predictions to DataArray using _create_dataarray_from_tensor
        das_pred = []
        for i in range(len(batch_times)):
            da_pred = self._create_dataarray_from_tensor(
                tensor=batch_predictions_rescaled[i],
                time=batch_times[i],
                split="test",
                category="state",
            )
            # Unstack grid coords if necessary, this also avoids the need to
            # try to store a MultiIndex zarr dataset which is not supported by
            # xarray
            # if isinstance(self._datastore, BaseRegularGridDatastore):
            #    da_pred = self._datastore.unstack_grid_coords(da_pred)

            # First entry in da_pred.coords["time"] is time of first prediction,
            # so init time of forecast is one time step before
            t0 = da_pred.coords["time"].values[0] - np.array(
                self.step_length, dtype="timedelta64[s]"
            )
            da_pred.coords["start_time"] = t0
            da_pred.coords["elapsed_forecast_duration"] = da_pred.time - t0
            da_pred = da_pred.swap_dims({"time": "elapsed_forecast_duration"})
            da_pred.name = "state"
            das_pred.append(da_pred)

        da_pred_batch = xr.concat(das_pred, dim="start_time")

        # Apply chunking start_time and elapsed_forecast_duration, but leave
        # whole state in one chunk
        da_pred_batch = da_pred_batch.chunk(
            {"start_time": 1, "elapsed_forecast_duration": 1}
        )

        if batch_idx == 0:
            logger.info(f"Saving predictions to {zarr_output_path}")
            compressor = numcodecs.Blosc(
                cname="zstd", clevel=9, shuffle=numcodecs.Blosc.SHUFFLE
            )
            da_pred_batch.to_zarr(
                zarr_output_path,
                mode="w",
                consolidated=True,
                encoding={
                    "start_time": {
                        "units": "minutes since 2020-01-01T00:00:00Z",
                        "dtype": "int64",
                    },
                    "state": {"compressor": compressor},
                },
            )
        else:
            da_pred_batch.to_zarr(
                zarr_output_path, mode="a", append_dim="start_time"
            )

    # pylint: disable-next=unused-argument
    def test_step(self, batch, batch_idx):
        """
        Run test on single batch
        """
        # TODO Here batch_times can be used for plotting routines
        prediction, target, pred_std, batch_times = self.common_step(batch)
        # prediction: (B, pred_steps, num_interior_nodes, d_f) pred_std: (B,
        # pred_steps, num_interior_nodes, d_f) or (d_f,)

        time_step_loss = torch.mean(
            self.loss(
                prediction,
                target,
                pred_std,
            ),
            dim=0,
        )  # (time_steps-1,)
        mean_loss = torch.mean(time_step_loss)

        # Log loss per time step forward and mean
        test_log_dict = {
            f"test_loss_unroll{step}": time_step_loss[step - 1]
            for step in self.args.val_steps_to_log
        }
        test_log_dict["test_mean_loss"] = mean_loss

        self.log_dict(
            test_log_dict,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch["init_states"].shape[0],
        )

        # Compute all evaluation metrics for error maps Note: explicitly list
        # metrics here, as test_metrics can contain additional ones, computed
        # differently, but that should be aggregated on_test_epoch_end
        for metric_name in ("mse", "mae"):
            metric_func = metrics.get_metric(metric_name)
            batch_metric_vals = metric_func(
                prediction,
                target,
                pred_std,
                sum_vars=False,
            )  # (B, pred_steps, d_f)
            self.test_metrics[metric_name].append(batch_metric_vals)

        if self.output_std:
            # Store output std. per variable, spatially averaged
            mean_pred_std = torch.mean(pred_std, dim=-2)  # (B, pred_steps, d_f)
            self.test_metrics["output_std"].append(mean_pred_std)

        # Save per-sample spatial loss for specific times
        spatial_loss = self.loss(
            prediction, target, pred_std, average_grid=False
        )  # (B, pred_steps, num_interior_nodes)
        log_spatial_losses = spatial_loss[
            :, [step - 1 for step in self.args.val_steps_to_log]
        ]
        self.spatial_loss_maps.append(log_spatial_losses)
        # (B, N_log, num_interior_nodes)

        if self.args.save_eval_to_zarr_path:
            self._save_predictions_to_zarr(
                batch_times=batch_times,
                batch_predictions=prediction,
                batch_idx=batch_idx,
                zarr_output_path=self.args.save_eval_to_zarr_path,
            )

        # Plot example predictions (on rank 0 only)
        if (
            self.trainer.is_global_zero
            and self.plotted_examples < self.n_example_pred
        ):
            # Need to plot more example predictions
            n_additional_examples = min(
                prediction.shape[0],
                self.n_example_pred - self.plotted_examples,
            )

            self.plot_examples(
                batch,
                n_additional_examples,
                prediction=prediction,
                split="test",
            )

    def plot_examples(self, batch, n_examples, split, prediction=None):
        """
        Plot the first n_examples forecasts from batch

        batch: batch with data to plot corresponding forecasts for
        n_examples: number of forecasts to plot
        prediction: (B, pred_steps, num_interior_nodes, d_f),
            existing prediction. Generate if None.
        """
        if prediction is None:
            prediction, target, _, _ = self.common_step(batch)

        target = batch["target_states"]
        time = batch["batch_times"]

        # Rescale to original data scale
        prediction_rescaled = prediction * self.state_std + self.state_mean
        target_rescaled = target * self.state_std + self.state_mean

        # Iterate over the examples
        for pred_slice, target_slice, time_slice in zip(
            prediction_rescaled[:n_examples],
            target_rescaled[:n_examples],
            time[:n_examples],
        ):
            # Each slice is (pred_steps, num_interior_nodes, d_f)
            self.plotted_examples += 1  # Increment already here

            da_prediction = self._create_dataarray_from_tensor(
                tensor=pred_slice,
                time=time_slice,
                split=split,
                category="state",
            )  # .unstack("grid_index")
            da_target = self._create_dataarray_from_tensor(
                tensor=target_slice,
                time=time_slice,
                split=split,
                category="state",
            )  # .unstack("grid_index")

            var_vmin = (
                torch.minimum(
                    pred_slice.flatten(0, 1).min(dim=0)[0],
                    target_slice.flatten(0, 1).min(dim=0)[0],
                )
                .cpu()
                .numpy()
            )  # (d_f,)
            var_vmax = (
                torch.maximum(
                    pred_slice.flatten(0, 1).max(dim=0)[0],
                    target_slice.flatten(0, 1).max(dim=0)[0],
                )
                .cpu()
                .numpy()
            )  # (d_f,)
            var_vranges = list(zip(var_vmin, var_vmax))

            # Iterate over prediction horizon time steps
            for t_i, _ in enumerate(zip(pred_slice, target_slice), start=1):
                # Create one figure per plot variable at this time step
                var_figs = {
                    var_name: vis.plot_prediction(
                        datastore=self._datastore,
                        title=f"{var_name} ({var_unit}), "
                        f"t={t_i} ({self.step_length * t_i} h)",
                        vrange=var_vrange,
                        da_prediction=da_prediction.isel(
                            state_feature=var_i, time=t_i - 1
                        ).squeeze(),
                        da_target=da_target.isel(
                            state_feature=var_i, time=t_i - 1
                        ).squeeze(),
                    )
                    for var_i, (var_name, var_unit, var_vrange) in enumerate(
                        zip(
                            self._datastore.get_vars_names("state"),
                            self._datastore.get_vars_units("state"),
                            var_vranges,
                        )
                    )
                    if var_name in self.plot_vars
                }

                example_i = self.plotted_examples

                for var_name, fig in var_figs.items():

                    # We need treat logging images differently for different
                    # loggers. WANDB can log multiple images to the same key,
                    # while other loggers, as MLFlow, need unique keys for
                    # each image.
                    if isinstance(
                        self.logger,
                        (pl.loggers.WandbLogger, pl.loggers.MLFlowLogger),
                    ):
                        key = f"{var_name}_example_{example_i}"
                    else:
                        key = f"{var_name}_example"

                    if hasattr(self.logger, "log_image"):
                        self.logger.log_image(key=key, images=[fig], step=t_i)
                    else:
                        warnings.warn(
                            f"{self.logger} does not support image logging."
                        )

                plt.close(
                    "all"
                )  # Close all figs for this time step, saves memory

            # Save pred and target as .pt files
            torch.save(
                pred_slice.cpu(),
                os.path.join(
                    self.logger.save_dir,
                    f"example_pred_{self.plotted_examples}.pt",
                ),
            )
            torch.save(
                target_slice.cpu(),
                os.path.join(
                    self.logger.save_dir,
                    f"example_target_{self.plotted_examples}.pt",
                ),
            )

    def create_metric_log_dict(self, metric_tensor, prefix, metric_name):
        """
        Put together a dict with everything to log for one metric. Also saves
        plots as pdf and csv if using test prefix.

        metric_tensor: (pred_steps, d_f), metric values per time and variable
        prefix: string, prefix to use for logging metric_name: string, name of
        the metric

        Return: log_dict: dict with everything to log for given metric
        """
        log_dict = {}
        metric_fig = vis.plot_error_map(
            errors=metric_tensor,
            datastore=self._datastore,
        )
        full_log_name = f"{prefix}_{metric_name}"
        log_dict[full_log_name] = metric_fig

        if prefix == "test":
            # Save pdf
            metric_fig.savefig(
                os.path.join(self.logger.save_dir, f"{full_log_name}.pdf")
            )
            # Save errors also as csv
            np.savetxt(
                os.path.join(self.logger.save_dir, f"{full_log_name}.csv"),
                metric_tensor.cpu().numpy(),
                delimiter=",",
            )

        # Check if metrics are watched, log exact values for specific vars
        var_names = self._datastore.get_vars_names(category="state")
        if full_log_name in self.args.metrics_watch:
            for var_i, timesteps in self.args.var_leads_metrics_watch.items():
                var_name = var_names[var_i]
                for step in timesteps:
                    key = f"{full_log_name}_{var_name}_step_{step:04d}"
                    log_dict[key] = metric_tensor[step - 1, var_i]

        return log_dict

    def aggregate_and_plot_metrics(self, metrics_dict, prefix):
        """
        Aggregate and create error map plots for all metrics in metrics_dict

        metrics_dict: dictionary with metric_names and list of tensors
            with step-evals.
        prefix: string, prefix to use for logging
        """
        log_dict = {}
        xr_data_vars = {}
        for metric_name, metric_val_list in metrics_dict.items():
            metric_tensor = self.all_gather_cat(
                torch.cat(metric_val_list, dim=0)
            )  # (N_eval, pred_steps, d_f)

            if self.trainer.is_global_zero:
                metric_tensor_averaged = torch.mean(metric_tensor, dim=0)
                # (pred_steps, d_f)

                # Take square root after all averaging to change MSE to RMSE
                if "mse" in metric_name:
                    metric_tensor_averaged = torch.sqrt(metric_tensor_averaged)
                    metric_name = metric_name.replace("mse", "rmse")

                # NOTE: we here assume rescaling for all metrics is linear
                metric_rescaled = metric_tensor_averaged * self.state_std
                # (pred_steps, d_f)

                # Add to log dict
                log_dict.update(
                    self.create_metric_log_dict(
                        metric_rescaled, prefix, metric_name
                    )
                )

                # Add to xr.da dict
                xr_data_vars[metric_name] = (
                    ["variable", "lead_time"],
                    metric_rescaled.cpu().numpy().T,
                )

        # Ensure that log_dict has structure for
        # logging as dict(str, plt.Figure)
        assert all(
            isinstance(key, str) and isinstance(value, plt.Figure)
            for key, value in log_dict.items()
        )

        if self.trainer.is_global_zero and not self.trainer.sanity_checking:

            current_epoch = self.trainer.current_epoch

            for key, figure in log_dict.items():
                # For other loggers than wandb, add epoch to key.
                # Wandb can log multiple images to the same key, while other
                # loggers, such as MLFlow need unique keys for each image.
                if not isinstance(self.logger, pl.loggers.WandbLogger):
                    key = f"{key}-{current_epoch}"

                if hasattr(self.logger, "log_image"):
                    self.logger.log_image(key=key, images=[figure])

            plt.close("all")  # Close all figs

            # Create and save xr.ds
            num_steps = metric_rescaled.shape[0]
            lead_time_i = np.arange(num_steps) + 1  # Lead time in index
            lead_time_h = (
                (self.step_length * lead_time_i)
                .astype("timedelta64[s]")
                .astype("timedelta64[ns]")
            )  # Lead time in hours -> in ns for xr
            metric_ds = xr.Dataset(
                data_vars=xr_data_vars,
                coords={
                    "variable": self._datastore.get_vars_names(
                        category="state"
                    ),
                    "variable_units": (
                        "variable",
                        self._datastore.get_vars_units(category="state"),
                    ),
                    "variable_long_name": (
                        "variable",
                        self._datastore.get_vars_long_names(category="state"),
                    ),
                    "lead_time": lead_time_h,
                },
            )
            # Save as pickle
            output_path = os.path.join(
                self.logger.save_dir, f"{prefix}_metrics.pkl"
            )
            with open(output_path, "wb") as f:
                pickle.dump(metric_ds, f)

    def on_test_epoch_end(self):
        """
        Compute test metrics and make plots at the end of test epoch. Will
        gather stored tensors and perform plotting and logging on rank 0.
        """
        # Create error maps for all test metrics
        self.aggregate_and_plot_metrics(self.test_metrics, prefix="test")

        # Plot spatial loss maps
        spatial_loss_tensor = self.all_gather_cat(
            torch.cat(self.spatial_loss_maps, dim=0)
        )  # (N_test, N_log, num_interior_nodes)
        if self.trainer.is_global_zero:
            mean_spatial_loss = torch.mean(
                spatial_loss_tensor, dim=0
            )  # (N_log, num_interior_nodes)

            loss_map_figs = [
                vis.plot_spatial_error(
                    error=loss_map,
                    datastore=self._datastore,
                    title=f"Test loss, t={t_i} "
                    f"({self.step_length * t_i} h)",
                )
                for t_i, loss_map in zip(
                    self.args.val_steps_to_log, mean_spatial_loss
                )
            ]

            # log all to same key, sequentially
            for i, fig in enumerate(loss_map_figs):
                key = "test_loss"
                if not isinstance(self.logger, pl.loggers.WandbLogger):
                    key = f"{key}_{i}"
                if hasattr(self.logger, "log_image"):
                    self.logger.log_image(key=key, images=[fig])

            # also make without title and save as pdf
            pdf_loss_map_figs = [
                vis.plot_spatial_error(
                    error=loss_map, datastore=self._datastore
                )
                for loss_map in mean_spatial_loss
            ]
            pdf_loss_maps_dir = os.path.join(
                self.logger.save_dir, "spatial_loss_maps"
            )
            os.makedirs(pdf_loss_maps_dir, exist_ok=True)
            for t_i, fig in zip(self.args.val_steps_to_log, pdf_loss_map_figs):
                fig.savefig(
                    os.path.join(pdf_loss_maps_dir, f"loss_t{t_i:04d}.pdf")
                )
            # save mean spatial loss as .pt file also
            torch.save(
                mean_spatial_loss.cpu(),
                os.path.join(self.logger.save_dir, "mean_spatial_loss.pt"),
            )

        self.spatial_loss_maps.clear()

    def on_load_checkpoint(self, checkpoint):
        """
        Perform any changes to state dict before loading checkpoint
        """
        loaded_state_dict = checkpoint["state_dict"]

        # Fine-tuning a stochastic model from a deterministic checkpoint:
        # take the (near-zero initialised) noise projections from this model
        for key, val in self.state_dict().items():
            if key.startswith("noise_proj.") and key not in loaded_state_dict:
                loaded_state_dict[key] = val.detach().clone()

        # Fix for loading older models after IneractionNet refactoring, where
        # the grid MLP was moved outside the encoder InteractionNet class
        if "g2m_gnn.grid_mlp.0.weight" in loaded_state_dict:
            replace_keys = list(
                filter(
                    lambda key: key.startswith("g2m_gnn.grid_mlp"),
                    loaded_state_dict.keys(),
                )
            )
            for old_key in replace_keys:
                new_key = old_key.replace(
                    "g2m_gnn.grid_mlp", "encoding_grid_mlp"
                )
                loaded_state_dict[new_key] = loaded_state_dict[old_key]
                del loaded_state_dict[old_key]
