# Standard library
import faulthandler
import json
import os
import random
import signal
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

# Third-party
# for logging the model:
import numpy as np
import pytorch_lightning as pl
import torch
from lightning_fabric.utilities import seed
from loguru import logger

# Local
from . import utils
from .config import load_config_and_datastores
from .models import EquiHiLAM, GraphLAM, HiLAM, HiLAMParallel
from .models.base_graph_model import BaseGraphModel
from .weather_dataset import WeatherDataModule, WeatherDatasetWithGraph
from .graph_data import build_graph_sizes, load_graph

MODELS = {
    "graph_lam": GraphLAM,
    "hi_lam": HiLAM,
    "hi_lam_parallel": HiLAMParallel,
    "equi_hi_lam": EquiHiLAM,
}

_FINISHED_OK = False


def check_domains_compatible(datastores, datastores_boundary, graph_names):
    """
    Check that several domains (one config each) can be trained together: one
    graph per domain, and the same variables and standardization statistics in
    all of them (the model is built from the first domain and de-standardizes
    every domain with its statistics).
    """
    if graph_names is not None:
        if len(graph_names) != len(datastores):
            raise ValueError(
                f"{len(datastores)} configs but {len(graph_names)} graphs: "
                "give one graph per config with --graph_names"
            )
        if len(set(graph_names)) != len(graph_names):
            raise ValueError(f"--graph_names must be distinct: {graph_names}")
    if len(datastores) < 2:
        return

    def compare(kind, ref, other, i, hint):
        for category in ["state", "forcing", "static"]:
            names_ref = ref.get_vars_names(category)
            names = other.get_vars_names(category)
            if list(names_ref) != list(names):
                raise ValueError(
                    f"{kind} {category} variables of domain {i} differ from "
                    f"domain 0: {names} != {names_ref}"
                )
            if len(names_ref) == 0:
                continue
            st_ref = ref.get_standardization_dataarray(category=category)
            st = other.get_standardization_dataarray(category=category)
            for var in st_ref.data_vars:
                if not np.allclose(st_ref[var].values, st[var].values):
                    raise ValueError(
                        f"{kind} standardization ({var}) of domain {i} differs "
                        f"from domain 0. Use the same statistics for all "
                        f"domains, e.g. {hint} pointing to the same datastore "
                        "config in every domain config."
                    )

    for i in range(1, len(datastores)):
        compare("interior", datastores[0], datastores[i], i,
                "datastore.overload_stats_path")
        if datastores_boundary[0] is not None:
            compare("boundary", datastores_boundary[0], datastores_boundary[i], i,
                    "datastore_boundary.overload_stats_path")


@logger.catch
def main(input_args=None):
    """Main function for training and evaluating models."""
    # `scancel -s USR1 <jobid>` dumps all thread stacks into the job log
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    # Default loguru to INFO if not specified, but we'll re-configure after parsing args
    import sys
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    parser = ArgumentParser(
        description="Train or evaluate NeurWP models for LAM"
    )
    parser.add_argument(
        "--config_paths",
        nargs="+",
        type=str,
        help="Paths to the configurations for neural-lam",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="graph_lam",
        help="Model architecture to train/evaluate (default: graph_lam)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed (default: 42)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of workers in data loader (default: 4)",
    )
    parser.add_argument(
        "--num_nodes",
        type=int,
        default=1,
        help="Number of nodes to use in DDP (default: 1)",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        type=str,
        default=["auto"],
        help="Devices to use for training. Can be the string 'auto' or a list "
        "of integer id's corresponding to the desired devices, e.g. "
        "'--devices 0 1'. Note that this cannot be used with SLURM, instead "
        "set 'ntasks-per-node' in the slurm setup (default: auto)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="upper epoch limit (default: 200)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="batch size (default: 4)"
    )
    parser.add_argument(
        "--load",
        type=str,
        help="Path to load model parameters from (default: None)",
    )
    parser.add_argument(
        "--restore_opt",
        action="store_true",
        help="If full training state should be restored with model "
        "(default: false)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=32,
        help="Numerical precision to use for model (32/16/bf16) (default: 32)",
    )
    parser.add_argument(
        "--num_sanity_steps",
        type=int,
        default=2,
        help="Number of sanity checking validation steps to run before starting"
        " training (default: 2)",
    )

    # Model architecture
    parser.add_argument(
        "--graph_names",
        type=str,
        nargs="+",
        default=["multiscale"],
        help="Graphs to load and use in graph-based model (default: multiscale)",
    )
    parser.add_argument(
        "--graph_dir",
        type=str,
        default=None,
        help="Root directory containing graph artifacts (default: <datastore.root_path>/graph)",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=64,
        help="Dimensionality of hidden representations (default: 64)",
    )
    parser.add_argument(
        "--hidden_dim_grid",
        type=int,
        help=(
            "Dimensionality of hidden representations related to grid nodes "
            "(grid encodings and in grid-level MLPs)"
            "(default: None, use same as hidden_dim)"
        ),
    )
    parser.add_argument(
        "--hidden_layers",
        type=int,
        default=1,
        help="Number of hidden layers in all MLPs (default: 1)",
    )
    parser.add_argument(
        "--processor_layers",
        type=int,
        default=4,
        help="Number of GNN layers in processor GNN (default: 4)",
    )
    parser.add_argument(
        "--mesh_aggr",
        type=str,
        default="sum",
        help="Aggregation to use for m2m processor GNN layers (sum/mean) "
        "(default: sum)",
    )
    parser.add_argument(
        "--output_std",
        action="store_true",
        help="If models should additionally output std.-dev. per "
        "output dimensions "
        "(default: False (no))",
    )
    parser.add_argument(
        "--num_quantiles",
        type=int,
        default=0,
        help="Number of quantiles to predict per output dimension. "
        "If >0, models will output these quantiles. (default: 0)",
    )
    parser.add_argument(
        "--shared_grid_embedder",
        action="store_true",  # Default to separate embedders
        help="If the same embedder MLP should be used for interior and boundary"
        " grid nodes. Note that this requires the same dimensionality for "
        "both kinds of grid inputs. (default: False (no))",
    )
    parser.add_argument(
        "--time_delta_enc_dim",
        type=int,
        help="Dimensionality of positional encoding for time deltas of boundary"
        " forcing. If None, same as hidden_dim. If given, must be even "
        "(default: None)",
    )
    parser.add_argument(
        "--dynamic_time_deltas",
        action="store_true",
        help="If models should use dynamically computed time-deltas between"
        "interior and boundary time steps (default: False (no))",
    )

    # Training options
    parser.add_argument(
        "--ar_steps_train",
        type=int,
        default=1,
        help="Number of steps to unroll prediction for in loss function "
        "(default: 1)",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="wmse",
        help="Loss function to use, see metric.py (default: wmse)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-4,
        help="Minimum learning rate for cosine annealing (default: 1e-4)",
    )
    parser.add_argument(
        "--ensemble_size",
        type=int,
        default=1,
        help="Number of ensemble members unrolled per sample in training and "
        "validation, use with --loss fair_crps and --noise_dim > 0. "
        "Evaluation always produces one member, select it with --seed "
        "(default: 1)",
    )
    parser.add_argument(
        "--noise_dim",
        type=int,
        default=0,
        help="Dimension of the Gaussian noise vector added to each mesh node "
        "of the levels in --noise_levels at every step, making the model "
        "stochastic (hierarchical models only, default: 0 (deterministic))",
    )
    parser.add_argument(
        "--noise_levels",
        nargs="+",
        type=int,
        default=[1, 2],
        help="Mesh levels (0 = finest) that receive noise (default: 1 2)",
    )
    parser.add_argument(
        "--crps_tile_km",
        nargs="*",
        type=float,
        default=[],
        help="Add a fair CRPS term on tile means over square tiles of these "
        "sizes (km) to the loss in training and validation, so that "
        "spatially uncorrelated spread is not rewarded "
        "(--loss fair_crps only, default: none)",
    )
    parser.add_argument(
        "--crps_cell_weight",
        type=float,
        default=1.0,
        help="Weight of the grid-cell term of the loss in training and "
        "validation, relative to the --crps_tile_km terms (default: 1)",
    )
    parser.add_argument(
        "--small_scale_weight",
        type=float,
        default=0.0,
        help="Weight of a penalty on the mismatch between the small-scale "
        "amplitude of each predicted member and that of the target, in "
        "training and validation (see --small_scale_tiles_km, default: 0)",
    )
    parser.add_argument(
        "--small_scale_tiles_km",
        nargs=2,
        type=float,
        default=[1.0, 8.0],
        help="Inner and region tile size (km) for --small_scale_weight: the "
        "small-scale part is the deviation from the inner tile mean, its "
        "RMS amplitude is compared per region tile (default: 1 8)",
    )
    parser.add_argument(
        "--crps_tile_weights",
        nargs="*",
        type=float,
        default=None,
        help="Weight of each --crps_tile_km term relative to the grid-cell "
        "term (default: 1 for every size)",
    )
    parser.add_argument(
        "--val_interval",
        type=int,
        default=1,
        help="Number of epochs training between each validation run "
        "(default: 1)",
    )
    parser.add_argument(
        "--grad_checkpointing",
        action="store_true",
        help="If gradient checkpointing should be used in-between each "
        "unrolling step (default: false)",
    )

    # Evaluation options
    parser.add_argument(
        "--eval",
        type=str,
        help="Eval model on given data split (val/test) "
        "(default: None (train model))",
    )
    parser.add_argument(
        "--ar_steps_eval",
        type=int,
        default=10,
        help="Number of steps to unroll prediction for during evaluation "
        "(default: 10)",
    )
    parser.add_argument(
        "--n_example_pred",
        type=int,
        default=1,
        help="Number of example predictions to plot during evaluation "
        "(default: 1)",
    )
    parser.add_argument(
        "--eval_init_times",
        nargs="*",
        default=[0, 12],
        help="List of init times (UTC) where validation and evaluation "
        "forecasts should be started from (default: 0, 12)",
    )
    parser.add_argument(
        "--eval_start_stride",
        type=int,
        default=1,
        help="Evaluate only every n-th forecast start time of the eval split, "
        "e.g. 18 for 3 h apart with 10 min steps (default: 1 (all))",
    )
    parser.add_argument(
        "--eval_start_offset",
        type=int,
        default=0,
        help="Index of the first forecast start time of the eval split kept "
        "with --eval_start_stride, e.g. to align starts to full hours "
        "(default: 0)",
    )
    parser.add_argument(
        "--save_eval_to_zarr_path",
        type=str,
        help="Save evaluation results to zarr dataset at given path ",
    )
    parser.add_argument(
        "--plot_vars",
        nargs="+",
        type=str,
        default=["t2m"],
        help="List of variables to plot during eval (default: t2m)",
    )

    # Logger Settings
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level for loguru (default: INFO)",
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="wandb",
        choices=["wandb", "mlflow"],
        help="Logger to use for training (wandb/mlflow) (default: wandb)",
    )
    parser.add_argument(
        "--logger-project",
        type=str,
        default="neural_lam",
        help="Logger project name, for eg. Wandb (default: neural_lam)",
    )
    parser.add_argument(
        "--logger_run_name",
        type=str,
        default=None,
        help="Logger run name, for e.g. MLFlow (with default value `None` neural-lam default format string is used)",
    )
    parser.add_argument(
        "--val_steps_to_log",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5, 10, 15, 19],
        help="Steps to log val loss for (default: 1 2 3 5 10 15 19)",
    )
    parser.add_argument(
        "--limit_train_batches",
        type=float,
        default=1.0,
        help="Fraction (<= 1) or number (> 1) of training batches per epoch "
        "(default: 1.0, all; for quick tests)",
    )
    parser.add_argument(
        "--limit_val_batches",
        type=float,
        default=1.0,
        help="Fraction (<= 1) or number (> 1) of validation batches "
        "(default: 1.0, all; for quick tests)",
    )
    parser.add_argument(
        "--metrics_watch",
        nargs="+",
        default=[],
        help="List of metrics to watch, including any prefix (e.g. val_rmse)",
    )
    parser.add_argument(
        "--var_leads_metrics_watch",
        type=str,
        default="{}",
        help="""JSON string with variable-IDs and lead times to log watched
             metrics (e.g. '{"1": [1, 2], "3": [3, 4]}')""",
    )
    parser.add_argument(
        "--num_past_forcing_steps",
        type=int,
        default=1,
        help="Number of past time steps to use as forcing input (default: 1)",
    )
    parser.add_argument(
        "--num_future_forcing_steps",
        type=int,
        default=1,
        help="Number of future time steps to use as forcing input (default: 1)",
    )
    parser.add_argument(
        "--num_past_boundary_steps",
        type=int,
        default=1,
        help="Number of past time steps to use as boundary input (default: 1)",
    )
    parser.add_argument(
        "--num_future_boundary_steps",
        type=int,
        default=1,
        help="Number of future time steps to use as boundary input "
        "(default: 1)",
    )
    parser.add_argument(
        "--advect",
        choices=["none", "fixed", "online"],
        default="none",
        help="Advect-then-correct (graph models): warp X_t by a displacement "
        "estimated by cross-correlation of the two input states over "
        "interior + boundary band (neural_lam.warp), give the warped state "
        "and the displacement to the network as inputs, and predict the "
        "residual to the warped state. fixed: displacement from the initial "
        "states, kept over the rollout; online: re-estimated at every step "
        "from the last two states. Needs num_past_boundary_steps >= 2 "
        "(default: none)",
    )
    parser.add_argument(
        "--advect_vars",
        nargs="+",
        default=["qv_2m", "u_10m", "v_10m", "t_2m"],
        help="State variables correlated for the --advect displacement "
        "(default: qv_2m u_10m v_10m t_2m)",
    )
    parser.add_argument(
        "--advect_nn_vars",
        nargs="+",
        default=[],
        help="With --advect: state variables warped with nearest-neighbour "
        "instead of linear interpolation, which keeps all-or-nothing fields "
        "(cloud water, rain) free of fractional values at their edges "
        "(default: none)",
    )
    parser.add_argument(
        "--synthetic_shift",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN_KM", "MAX_KM"),
        help="Synthetic transport task (T0): targets are X_t low-passed and "
        "moved by a displacement of random direction and magnitude in "
        "[MIN_KM, MAX_KM] per step, given as two forcing channels "
        "(SyntheticShiftDataset). Applies to all splits",
    )
    parser.add_argument(
        "--synthetic_lowpass_km",
        type=float,
        default=3.0,
        help="Scales kept in the --synthetic_shift targets (default: 3.0)",
    )
    parser.add_argument(
        "--equi_vector_dim",
        type=int,
        default=64,
        help="equi_hi_lam: number of vector channels per node (default: 64)",
    )
    parser.add_argument(
        "--equi_vector_pairs",
        nargs="+",
        default=["u_10m,v_10m"],
        help="equi_hi_lam: state variables that form horizontal vectors, as "
        "'east,north' pairs (default: u_10m,v_10m)",
    )
    parser.add_argument(
        "--equi_transport_levels",
        nargs="*",
        type=int,
        default=[],
        help="equi_hi_lam: mesh levels with a semi-Lagrangian transport block "
        "after the up sweep of every processor layer (default: none)",
    )
    parser.add_argument(
        "--equi_transport_sigma_km",
        nargs="*",
        type=float,
        default=[],
        help="equi_hi_lam: initial kernel width per transport level, km "
        "(default: 1 km each)",
    )
    parser.add_argument(
        "--equi_transport_radius_km",
        type=float,
        default=12.0,
        help="equi_hi_lam: neighbourhood radius of the transport blocks, km "
        "(default: 12)",
    )
    parser.add_argument(
        "--equi_transport_heads",
        type=int,
        default=4,
        help="equi_hi_lam: departure points per node in a transport block "
        "(default: 4)",
    )
    parser.add_argument(
        "--equi_m2g_vectors",
        choices=["full", "interp", "gauss"],
        default="full",
        help="equi_hi_lam: vector messages of the decoder (m2g). full: edge-frame "
        "and sender terms, gated and normalised update; interp: a convex "
        "combination of the mesh vectors (learned weights summing to 1 per "
        "grid node), linear update; gauss: as interp with fixed Gaussian "
        "weights of the edge length (--equi_m2g_sigma_km), which leave no "
        "imprint of the mesh (default: full)",
    )
    parser.add_argument(
        "--equi_m2g_sigma_km",
        type=float,
        default=0.45,
        help="equi_hi_lam with --equi_m2g_vectors gauss: width (km) of the "
        "Gaussian decoder weights; use an m2g graph with enough mesh nodes per "
        "grid node for the kernel to be small at its edge (default: 0.45)",
    )
    parser.add_argument(
        "--equi_gate_vars",
        nargs="+",
        default=[],
        help="equi_hi_lam: all-or-nothing state variables (e.g. tqc_dia "
        "rain_gsp_rate) with a per-cell gate on the state: new = p * A, p a "
        "cloud probability trained with binary cross-entropy on x > threshold, "
        "A >= 0; evaluation outputs the thresholded mask times A (default: none)",
    )
    parser.add_argument(
        "--equi_gate_thresholds",
        nargs="+",
        type=float,
        default=[],
        help="equi_hi_lam: physical thresholds of --equi_gate_vars (e.g. 1e-3 "
        "2.8e-5)",
    )
    parser.add_argument(
        "--equi_cloud_inputs",
        action="store_true",
        help="equi_hi_lam: the mask (x > threshold) and log amount of "
        "--equi_gate_vars of both input states as extra interior inputs",
    )
    parser.add_argument(
        "--equi_no_gate",
        action="store_true",
        help="equi_hi_lam: with --equi_gate_vars, no gate (only the inputs of "
        "--equi_cloud_inputs)",
    )
    parser.add_argument(
        "--equi_gate_eval",
        choices=["hard", "soft"],
        default="hard",
        help="equi_hi_lam gate outside training: hard, the thresholded mask "
        "times A; soft, p * A (default: hard)",
    )
    parser.add_argument(
        "--equi_gate_bce_weight",
        type=float,
        default=1.0,
        help="equi_hi_lam: weight of the gate's binary cross-entropy (default: 1)",
    )
    parser.add_argument(
        "--equi_gate_log_weight",
        type=float,
        default=0.1,
        help="equi_hi_lam: weight of the squared error of log A in cells cloudy "
        "in the target (default: 0.1)",
    )
    parser.add_argument(
        "--equi_no_warp",
        action="store_true",
        help="equi_hi_lam with --advect: estimate the displacement but do not "
        "warp X_t; the displacement is a vector input (and the transport "
        "displacement with --equi_transport_fixed_disp)",
    )
    parser.add_argument(
        "--equi_transport_fixed_disp",
        action="store_true",
        help="equi_hi_lam with --synthetic_shift or --advect: departure "
        "displacement of every transport block and head fixed to the given "
        "shift d or to the estimated displacement (averaged onto the mesh "
        "nodes), transport only after the last processor layer",
    )
    args = parser.parse_args(input_args)

    # Re-configure loguru with desired level
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)

    args.var_leads_metrics_watch = {
        int(k): v for k, v in json.loads(args.var_leads_metrics_watch).items()
    }

    # Asserts for arguments
    assert (
        len(args.config_paths) > 0
    ), "Specify at least one config with --config_paths"
    assert args.model in MODELS, f"Unknown model: {args.model}"
    assert args.eval in (
        None,
        "val",
        "test",
    ), f"Unknown eval setting: {args.eval}"
    for step in args.val_steps_to_log:
        assert step <= args.ar_steps_eval, (
            f"Can not log validation step {step} when validation is "
            f"only unrolled {args.ar_steps_eval} steps."
        )
    assert (
        args.load or not args.restore_opt
    ), "Can not restore opt state when not loading a checkpoint"
    assert args.ensemble_size >= 1, "ensemble_size must be >= 1"
    if args.ensemble_size > 1:
        assert args.noise_dim > 0, (
            "ensemble_size > 1 requires noise_dim > 0, otherwise all "
            "members are identical"
        )
        assert args.loss == "fair_crps", (
            "ensemble_size > 1 is only meaningful with --loss fair_crps"
        )
    if args.crps_tile_km:
        assert args.loss == "fair_crps", "--crps_tile_km needs --loss fair_crps"
        assert args.crps_tile_weights is None or len(
            args.crps_tile_weights
        ) == len(args.crps_tile_km), (
            "--crps_tile_weights needs one weight per --crps_tile_km"
        )
    if args.noise_dim > 0:
        assert args.model in ("hi_lam", "hi_lam_parallel"), (
            "noise_dim > 0 is only implemented for hierarchical models"
        )

    if args.advect != "none" or args.synthetic_shift is not None:
        assert args.num_past_boundary_steps >= 2, (
            "--advect and --synthetic_shift need the band state at t-1 and "
            "t: --num_past_boundary_steps >= 2"
        )
    if args.equi_transport_sigma_km:
        assert len(args.equi_transport_sigma_km) == len(
            args.equi_transport_levels
        ), "--equi_transport_sigma_km needs one width per transport level"
    if args.advect != "none":
        assert args.model in (
            "graph_lam",
            "hi_lam",
            "hi_lam_parallel",
            "equi_hi_lam",
        ), (
            "--advect is implemented for the graph models"
        )

    # Get an (actual) random run id as a unique identifier
    random_run_id = random.randint(0, 9999)

    # Set seed
    seed.seed_everything(args.seed)

    # Load neural-lam configuration and datastore to use
    # Load all neural-lam configurations and datastores
    configs = []
    datastores = []
    datastores_boundary = []
    for config_path in args.config_paths:
        c, ds, dsb = load_config_and_datastores(config_path)
        configs.append(c)
        datastores.append(ds)
        datastores_boundary.append(dsb)

    # Select model class
    ModelClass = MODELS[args.model]

    # Prepare graph metadata for graph-based models
    graph_sizes = None
    graph_names = args.graph_names if issubclass(ModelClass, BaseGraphModel) else None
    check_domains_compatible(datastores, datastores_boundary, graph_names)
    if graph_names is not None:
        graph_root = Path(args.graph_dir) if args.graph_dir else Path(datastores[0].root_path) / "graph"
        graph_dir_path = graph_root / graph_names[0]
        graph_features_and_edges = load_graph(graph_dir_path, datastores[0])
        graph_sizes = build_graph_sizes(graph_features_and_edges)

    # Create datamodule
    data_module = WeatherDataModule(
        datastores=datastores,
        datastores_boundary=datastores_boundary,
        ar_steps_train=args.ar_steps_train,
        ar_steps_eval=args.ar_steps_eval,
        standardize=True,
        num_past_forcing_steps=args.num_past_forcing_steps,
        num_future_forcing_steps=args.num_future_forcing_steps,
        num_past_boundary_steps=args.num_past_boundary_steps,
        num_future_boundary_steps=args.num_future_boundary_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        # Make sure that dataset provided for eval contains correct split
        eval_split=args.eval if args.eval is not None else "test",
        eval_init_times=args.eval_init_times,
        eval_start_stride=args.eval_start_stride,
        eval_start_offset=args.eval_start_offset,
        dynamic_time_deltas=args.dynamic_time_deltas,
        excluded_intervals=configs[0].training.excluded_intervals,
        graph_names=graph_names,
        graph_dir=args.graph_dir,
        synthetic_shift=args.synthetic_shift,
        synthetic_lowpass_km=args.synthetic_lowpass_km,
    )

    # Instantiate model + trainer
    if torch.cuda.is_available():
        device_name = "cuda"
        torch.set_float32_matmul_precision(
            "high"
        )  # Allows using Tensor Cores on A100s
    else:
        device_name = "cpu"

    # Set devices to use
    if args.devices == ["auto"]:
        devices = "auto"
    else:
        try:
            devices = [int(i) for i in args.devices]
        except ValueError:
            raise ValueError("devices should be 'auto' or a list of integers")

    # Load model parameters Use new args for model
    ModelClass = MODELS[args.model]
    if args.load and not args.restore_opt:
        # Restore only model weights, not opt setup
        model = ModelClass.load_from_checkpoint(
            args.load,
            args=args,
            config=configs[0],
            datastore=datastores[0],
            datastore_boundary=datastores_boundary[0],
            graph_sizes=graph_sizes if graph_names is not None else None,
            weights_only=False,
        )
    else:
        model = ModelClass(
            args,
            config=configs[0],
            datastore=datastores[0],
            datastore_boundary=datastores_boundary[0],
            graph_sizes=graph_sizes if graph_names is not None else None,
        )

    if args.eval:
        prefix = f"eval-{args.eval}-"
    else:
        prefix = "train-"

    if args.logger_run_name:
        run_name = args.logger_run_name
    elif args.load:
        last_ckpt = torch.load(args.load, weights_only=False)
        path_last_ckpt = Path(
            list(last_ckpt["callbacks"].values())[0]["last_model_path"]
        )
        run_name = path_last_ckpt.parts[-2]
        if args.eval:
            run_name = run_name + "-eval"
    else:
        run_name = (
            f"{prefix}{args.model}-{args.processor_layers}x{args.hidden_dim}-"
            f"{time.strftime('%m_%d_%H')}-{random_run_id:04d}"
        )

    callbacks = []
    # Checkpoint each 2 epochs
    callbacks.append(
        pl.callbacks.ModelCheckpoint(
            dirpath=f"saved_models/{run_name}",
            filename="{epoch:03d}-{step:07d}",
            save_top_k=-1,
            every_n_epochs=2,
            save_last=True,
            save_on_train_epoch_end=True,
        )
    )

    training_logger = utils.setup_training_logger(
        datastore=datastores[0], args=args, run_name=run_name
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        deterministic=True,
        strategy="ddp",
        accelerator=device_name,
        num_nodes=args.num_nodes,
        devices=devices,
        logger=training_logger,
        log_every_n_steps=1,
        callbacks=callbacks,
        check_val_every_n_epoch=args.val_interval,
        # several domains: DomainBatchSampler shards the batches over the
        # ranks itself
        use_distributed_sampler=len(datastores) == 1,
        limit_train_batches=(
            int(args.limit_train_batches)
            if args.limit_train_batches > 1
            else args.limit_train_batches
        ),
        limit_val_batches=(
            int(args.limit_val_batches)
            if args.limit_val_batches > 1
            else args.limit_val_batches
        ),
        precision=args.precision,
        num_sanity_val_steps=args.num_sanity_steps,
    )

    # Only init once, on rank 0 only
    if trainer.global_rank == 0:
        utils.init_training_logger_metrics(
            training_logger, val_steps=args.val_steps_to_log
        )  # Do after initializing logger
    if args.eval:
        trainer.test(
            model=model,
            datamodule=data_module,
            ckpt_path=args.load,
            weights_only=False
        )
    else:
        # Only feed fit method with checkpoint path if restore_opt
        ckpt_for_fit = args.load if args.restore_opt else None
        trainer.fit(model=model, datamodule=data_module, ckpt_path=ckpt_for_fit, weights_only=False)

    global _FINISHED_OK
    _FINISHED_OK = True


if __name__ == "__main__":
    main()
    if _FINISHED_OK:
        # Jobs hung for hours in interpreter shutdown hooks after finishing
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    # logger.catch swallows exceptions, so report failure through the exit
    # code for Slurm afterok dependencies
    sys.exit(1)
