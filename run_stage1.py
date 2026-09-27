#!/usr/bin/env python3
r"""Command-line entry point for Stage 1 (relative depth extraction).

Examples:
    Single image, defaults from the config file::

        python run_stage1.py --input sample_data/scene.tif \\
            --output-dir outputs/ --config configs/default.yaml

    A whole directory, overriding two settings (CLI beats the config file)::

        python run_stage1.py --input sample_data/ --output-dir outputs/ \\
            --config configs/default.yaml --model-size small --max-tile-size 512

Exit codes:
    ``0`` every image succeeded, ``1`` the batch ran but at least one image
    failed, ``2`` the run could not start (bad config, missing input, model
    would not load), ``130`` interrupted with Ctrl-C.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support running straight from a clone ("python run_stage1.py") without an
# install step, which is the path a judge or a teammate will take first.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stage1_depth import (  # noqa: E402  (path setup must precede the import)
    Stage1Error,
    __version__,
    configure_logging,
    get_logger,
    load_config,
    run_batch,
)

logger = get_logger("cli")

EXIT_OK = 0
EXIT_PARTIAL_FAILURE = 1
EXIT_STARTUP_FAILURE = 2
EXIT_INTERRUPTED = 130


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Every optional setting defaults to ``None`` rather than to its real
    default, so that "flag not given" is distinguishable from "flag given the
    same value as the default". Only the flags the user actually typed are
    passed to :func:`stage1_depth.load_config` as overrides, which is what
    makes CLI-beats-config-file work without the CLI silently overriding every
    config file key.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="run_stage1.py",
        description=(
            "Stage 1: extract unitless relative depth from single-view RGB "
            "imagery with Depth Anything V2. Output is NOT elevation in "
            "metres; Stage 2 calibration is required for that."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Settings resolve in this order, later winning:\n"
            "  1. built-in defaults  2. --config YAML  3. the flags below\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"stage1 {__version__}")

    required = parser.add_argument_group("input and output")
    required.add_argument(
        "--input", required=True, metavar="PATH",
        help="A single image file, or a directory to process in batch mode.",
    )
    required.add_argument(
        "--output-dir", required=True, metavar="DIR",
        help="Directory for depth arrays, previews, GeoTIFFs and sidecars.",
    )
    required.add_argument(
        "--config", metavar="YAML", default=None,
        help="YAML config file. Omit to use built-in defaults.",
    )

    model = parser.add_argument_group("model and tiling")
    model.add_argument(
        "--model-size", choices=("small", "base", "large"), default=None,
        help="Depth Anything V2 checkpoint size (default: large).",
    )
    model.add_argument(
        "--model-id", default=None, metavar="REPO",
        help=(
            "Explicit Hugging Face repo id or local snapshot directory, "
            "overriding --model-size. Use only to pin a fork or run offline."
        ),
    )
    model.add_argument(
        "--max-tile-size", type=int, default=None, metavar="PX",
        help="Tile images larger than this, in pixels (default: 1024).",
    )
    model.add_argument(
        "--overlap", type=int, default=None, metavar="PX",
        help="Overlap between neighbouring tiles, in pixels (default: 128).",
    )
    model.add_argument(
        "--feather", choices=("cosine", "linear"), default=None,
        help="Shape of the blend ramp across tile overlaps (default: cosine).",
    )
    model.add_argument(
        "--align-tiles", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Solve one value-frame offset per tile across all overlaps "
            "before blending (default: on). --no-align-tiles leaves each "
            "tile exactly as predicted, which makes real seams visible in "
            "value terms even though feathering hides the step."
        ),
    )
    model.add_argument(
        "--device", choices=("auto", "cuda", "mps", "cpu"), default=None,
        help="Compute device (default: auto — CUDA, else Apple Metal, else CPU).",
    )
    model.add_argument(
        "--allow-mps", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Whether --device auto may select Apple Metal (default: yes). "
            "--no-allow-mps forces CPU on macOS, e.g. to match a CUDA run."
        ),
    )
    model.add_argument(
        "--half-precision", action=argparse.BooleanOptionalAction, default=None,
        help="Run inference in float16. Honoured on CUDA only (default: off).",
    )

    inputs = parser.add_argument_group("input handling")
    inputs.add_argument(
        "--recursive", action=argparse.BooleanOptionalAction, default=None,
        help="In batch mode, also search subdirectories (default: off).",
    )
    inputs.add_argument(
        "--extensions", nargs="+", default=None, metavar="EXT",
        help=(
            "File extensions to accept in batch mode, e.g. --extensions .tif "
            ".png (default: .png .jpg .jpeg .tif .tiff). A leading dot is "
            "optional."
        ),
    )
    inputs.add_argument(
        "--stretch-percentiles", nargs=2, type=float, default=None,
        metavar=("LOW", "HIGH"),
        help=(
            "Percentile clip used to render non-8-bit rasters into 0-255 "
            "(default: 2 98)."
        ),
    )
    inputs.add_argument(
        "--memory-safety-fraction", type=float, default=None, metavar="FRAC",
        help=(
            "Largest share of detected available RAM one image may claim "
            "before Stage 1 refuses it (default: 0.6)."
        ),
    )

    outputs = parser.add_argument_group("outputs")
    outputs.add_argument(
        "--colormap", choices=("viridis", "turbo"), default=None,
        help="Colormap for the preview PNG (default: viridis).",
    )
    outputs.add_argument(
        "--overwrite", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Re-process inputs whose outputs already exist (default: on). "
            "--no-overwrite resumes an interrupted batch."
        ),
    )
    outputs.add_argument(
        "--save-npy", action=argparse.BooleanOptionalAction, default=None,
        help="Write the full-precision depth array (default: on).",
    )
    outputs.add_argument(
        "--save-preview", dest="save_colormap",
        action=argparse.BooleanOptionalAction, default=None,
        help="Write the colorized preview PNG (default: on).",
    )
    outputs.add_argument(
        "--save-geotiff", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Write a GeoTIFF for georeferenced input (default: on). Never "
            "written for input with no CRS, regardless of this flag."
        ),
    )
    outputs.add_argument(
        "--save-metadata", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Write the JSON reproducibility sidecar (default: on). Turning "
            "this off loses the run's provenance; do not do it for runs whose "
            "numbers will be reported."
        ),
    )

    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default=None,
        help="Logging verbosity (default: INFO). DEBUG logs every tile.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the batch, and map the outcome to an exit code.

    Args:
        argv: Argument vector, defaulting to :data:`sys.argv` minus the program
            name. Passing it explicitly is what makes the CLI testable.

    Returns:
        A process exit code; see the module docstring.
    """
    args = build_parser().parse_args(argv)

    # Every config field is listed here. A flag the user did not type arrives
    # as None and load_config() drops it, so "not given" never clobbers a
    # value set in the YAML file.
    overrides = {
        "model_size": args.model_size,
        "model_id": args.model_id,
        "max_tile_size": args.max_tile_size,
        "overlap": args.overlap,
        "feather": args.feather,
        "align_tiles": args.align_tiles,
        "device": args.device,
        "allow_mps": args.allow_mps,
        "half_precision": args.half_precision,
        "recursive": args.recursive,
        "extensions": args.extensions,
        "stretch_percentiles": args.stretch_percentiles,
        "memory_safety_fraction": args.memory_safety_fraction,
        "colormap": args.colormap,
        "overwrite": args.overwrite,
        "save_npy": args.save_npy,
        "save_colormap": args.save_colormap,
        "save_geotiff": args.save_geotiff,
        "save_metadata": args.save_metadata,
        "log_level": args.log_level,
    }

    try:
        config = load_config(args.config, overrides)
    except Stage1Error as exc:
        # Logging is not configured yet, so write straight to stderr.
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_STARTUP_FAILURE

    configure_logging(config.log_level)
    logger.info(
        "Stage 1 v%s | checkpoint=%s | tiles=%dpx overlap=%dpx",
        __version__, config.resolved_model_id, config.max_tile_size, config.overlap,
    )

    try:
        summary = run_batch(args.input, args.output_dir, config)
    except Stage1Error as exc:
        logger.error("Stage 1 could not run: %s", exc)
        return EXIT_STARTUP_FAILURE
    except KeyboardInterrupt:
        logger.warning("Interrupted; partial outputs may remain in the output directory.")
        return EXIT_INTERRUPTED

    if summary.failures:
        logger.error(
            "%d image(s) failed: %s",
            len(summary.failures),
            ", ".join(path.name for path, _ in summary.failures),
        )
        return EXIT_PARTIAL_FAILURE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
