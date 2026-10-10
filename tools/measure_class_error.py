#!/usr/bin/env python3
"""Measure this pipeline's typical error per land-cover class, per city.

The viewer shows a judge "typical error by land cover". Those numbers have to
come from a run that can be repeated, not from a table transcribed out of a
document: the last provenance bug in this project was a hardcoded data-source
name that outlived the thing it named. This script produces the file the viewer
reads, by running the real pipeline and the real validation harness:

    Stage 1 depth -> Tier C GCP calibration -> validation harness

Every number in the output is the harness's own, with its masking rule, its
insufficient-coverage decisions and the provenance of the run attached.

Example:
    HF_HUB_OFFLINE=1 ./.venv/bin/python tools/measure_class_error.py \\
        --ground-truth sample_data --output configs/class_error.json

Exit codes:
    ``0`` success, ``2`` the run could not start or produced nothing scoreable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stage1_depth import (  # noqa: E402
    DepthAnythingV2,
    load_config,
    load_image,
    select_device,
)
from stage2_calibration import GCPCalibrator  # noqa: E402
from validation import (  # noqa: E402
    GAMUS_CLASS_NAMES,
    GamusGroundTruth,
    MaskRule,
    Prediction,
    ValidationError,
    apply_mask,
    evaluate,
    load_splits,
)

EXIT_OK = 0
EXIT_FAILURE = 2

logger = logging.getLogger("measure_class_error")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="measure_class_error.py",
        description=(
            "Measure per-class, per-city typical error (RMSE) for the Tier C "
            "pipeline and write it as a machine-readable file for the viewer."
        ),
    )
    parser.add_argument("--ground-truth", default="sample_data", metavar="DIR",
                        help="Converted GAMUS tiles (tools/gamus_convert.py).")
    parser.add_argument("--splits", default="configs/eval_splits.json", metavar="JSON",
                        help="Frozen splits, recorded so the output says which "
                             "split each tile came from.")
    parser.add_argument("--tiles", nargs="+", default=None,
                        help="Explicit tile stems. Default: every tile in the "
                             "ground-truth directory.")
    parser.add_argument("--config", default="configs/default.yaml", metavar="YAML",
                        help="Stage 1 config.")
    parser.add_argument("--model-size", default=None,
                        help="Override the config's checkpoint size.")
    parser.add_argument("--anchors", type=int, default=100,
                        help="Ground control points per tile (default 100, the "
                             "count PROJECT_CONTEXT 4.2 reports).")
    parser.add_argument("--strategy", default="stratified", help="Anchor layout.")
    parser.add_argument("--fitter", default="affine", help="Fitter name.")
    parser.add_argument("--output", metavar="JSON",
                        default="src/stage3_render/data/class_error.json",
                        help="Where to write the result. The default is inside "
                             "the viewer's own directory because the browser "
                             "reads this file directly, and a second copy "
                             "elsewhere is a second thing to go stale.")
    return parser


def discover_stems(truth_dir: Path) -> list[str]:
    """List every tile stem present in a ground-truth directory.

    Args:
        truth_dir: Directory of converted GAMUS tiles.

    Returns:
        Sorted stems, derived from the ``*_ndsm.npy`` files.
    """
    return sorted(p.name[: -len("_ndsm.npy")] for p in truth_dir.glob("*_ndsm.npy"))


def split_of(splits: Any, stem: str) -> str | None:
    """Return which frozen split a tile belongs to.

    Args:
        splits: Loaded :class:`validation.EvalSplits`, or None.
        stem: Tile stem.

    Returns:
        ``"train"``, ``"val"``, ``"test"`` or None when unknown.
    """
    if splits is None:
        return None
    for name in ("train", "val", "test"):
        try:
            if stem in set(splits.stems(name)):
                return name
        except Exception:                                  # pragma: no cover
            continue
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the measurement.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    truth_dir = Path(args.ground_truth).expanduser()
    if not truth_dir.is_dir():
        logger.error("Ground-truth directory not found: %s", truth_dir)
        return EXIT_FAILURE

    stems = args.tiles or discover_stems(truth_dir)
    if not stems:
        logger.error("No tiles found in %s", truth_dir)
        return EXIT_FAILURE

    config = load_config(args.config)
    if args.model_size:
        config = dataclasses.replace(config, model_size=args.model_size)
    device = select_device(config.device)
    logger.info("Device %s, checkpoint %s", device.kind, config.model_size)
    model = DepthAnythingV2(config, device)

    truth = GamusGroundTruth(truth_dir)
    splits = None
    if args.splits and Path(args.splits).is_file():
        splits = load_splits(args.splits)

    rule = MaskRule()
    calibrator = GCPCalibrator(
        n_anchors=args.anchors, strategy=args.strategy, fitter_name=args.fitter,
    )

    heights: dict[str, np.ndarray] = {}
    anchors: dict[str, np.ndarray] = {}
    tile_notes: list[dict[str, Any]] = []
    for stem in stems:
        tile = truth.load(stem)
        image = next(
            (p for p in (truth_dir / f"{stem}{ext}" for ext in (".png", ".jpg", ".tif"))
             if p.is_file()), None,
        )
        if image is None:
            logger.warning("%s: no image beside the ground truth, skipped", stem)
            continue
        loaded = load_image(image, config)
        # GAMUS tiles are exactly 1024x1024, which is the single-tile path.
        depth = model.predict_tile(loaded.rgb)
        eligible = apply_mask(tile.ndsm, tile.labels, rule).valid
        if not eligible.any():
            logger.warning("%s: nothing eligible to anchor on, skipped", stem)
            continue
        calibration = calibrator.calibrate(depth, tile.ndsm, eligible, stem)
        heights[stem] = calibration.height_map
        anchors[stem] = calibration.anchor_mask
        tile_notes.append({
            "stem": stem,
            "city": tile.city,
            "split": split_of(splits, stem),
            "transform": calibration.transform.to_dict(),
            "fallback_reason": calibration.fallback_reason,
        })
        logger.info("%s (%s, %s): calibrated", stem, tile.city, split_of(splits, stem))

    if not heights:
        logger.error("No tile could be calibrated; nothing to measure.")
        return EXIT_FAILURE

    def predictor(stem: str, shape: tuple[int, int]) -> Prediction:
        """Return the calibrated heights for a tile."""
        return Prediction(heights[stem], "metres", stem,
                          producer=f"Tier C GCP ({args.anchors} anchors)")

    try:
        report = evaluate(
            predictor, truth, list(heights), rule,
            producer=(f"Tier C GCP, {args.anchors} anchors, {args.strategy}, "
                      f"{args.fitter}"),
            exclude_pixels=lambda stem: anchors[stem],
        )
    except ValidationError as exc:
        logger.error("Evaluation failed: %s", exc)
        return EXIT_FAILURE

    document = report.to_dict()
    document["provenance"] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "produced_by": "tools/measure_class_error.py",
        "pipeline": "Stage 1 Depth Anything V2 -> Tier C GCP -> validation harness",
        "stage1": model.provenance(),
        "calibration": {
            "tier": "C (GCP anchoring)",
            "n_anchors": args.anchors,
            "strategy": args.strategy,
            "fitter": args.fitter,
        },
        "ground_truth": {
            "dataset": "GAMUS",
            "directory": str(truth_dir),
            "quantity": "nDSM (height above ground), not DSM",
            "pixel_size_m": 0.33,
            "sensor": "aerial orthophoto",
            "splits_file": str(args.splits) if splits else None,
        },
        "tiles": tile_notes,
        "cities": sorted({t["city"] for t in tile_notes}),
        "class_names": {str(k): v for k, v in GAMUS_CLASS_NAMES.items()},
        # Sentences the viewer prints verbatim. They live here, beside the
        # numbers they qualify, so that the wording cannot drift from the run
        # that produced them -- the same reason the DEM's name is no longer
        # written into the viewer.
        "caveats": {
            "not_a_confidence": (
                "These are typical errors (RMSE) measured over whole scenes, "
                "not per-pixel confidences and not confidence intervals. They "
                "carry no coverage probability: a given pixel may be far "
                "better or far worse."
            ),
            "scene_average": (
                "A scene-wide average says nothing about any one object."
            ),
            "capture_time": (
                "GAMUS's LiDAR and its photography were captured at different "
                "times, so a moving or temporary object -- an aircraft, a "
                "parked vehicle -- cannot be validated at all."
            ),
            "coverage": (
                "A class with too few validated pixels is shown as 'not enough "
                "validation data' rather than as a number."
            ),
            "borrowed_region": (
                "This scene is not one of the cities these figures were "
                "measured on, so the values are borrowed and unvalidated for "
                "this region."
            ),
            "resolution": (
                "Measured on aerial orthophotos at 0.33 m per pixel. A scene at "
                "a different resolution or from a different sensor was not part "
                "of this measurement."
            ),
            "sample": (
                "Measured on the GAMUS tiles present in the ground-truth "
                "directory at the time of the run, not on the whole frozen val "
                "split. Each figure's pixel count states the coverage it has."
            ),
        },
    }

    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out)
    print(report.summary())
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
