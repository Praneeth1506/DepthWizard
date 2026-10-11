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
import shutil
import sys
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage1_depth import (  # noqa: E402
    DepthAnythingV2,
    load_config,
    load_image,
    select_device,
)
from stage2_calibration import GCPCalibrator  # noqa: E402
from stage2_calibration.anchors import sample_anchors  # noqa: E402
from gamus_convert import (  # noqa: E402
    ConversionError,
    convert_tile,
    discover_triplets,
)
from validation import (  # noqa: E402
    GAMUS_CLASS_NAMES,
    ConstantPredictor,
    EvaluationReport,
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


#: Where GAMUS lives. Public, CC-BY-4.0, no credential. Used only when
#: --fetch-missing is passed; the default path reads tiles already on disk.
GAMUS_REPO = "https://huggingface.co/datasets/earthflow/GAMUS"

#: Parallel downloads. The dataset is ten thousand small files behind a
#: redirect to a CDN, so the cost is dominated by per-file round trips rather
#: than by bandwidth: six workers ran at about a sixth of the link, sixteen
#: saturate it. Raise further only if the host tolerates it.
FETCH_WORKERS = 16

#: Seconds a single read may stall before the attempt is abandoned.
FETCH_TIMEOUT_S = 60

#: Attempts per file. A transient CDN failure should not cost the batch.
FETCH_ATTEMPTS = 3


def gamus_index(cache: Path) -> dict[str, list[str]]:
    """Map every GAMUS tile stem to its three file paths in the repo.

    The repo's own directory split is not ours: tiles our frozen split calls
    ``val`` may sit under ``heights/train/``, and NYC spells its imagery
    ``_IMG.h5`` where DC and PHL use ``_RGB.h5``. Both are read off the
    listing rather than assumed.

    Args:
        cache: File to cache the listing in, so a staged run fetches it once.

    Returns:
        Stem to list of repository paths.

    Raises:
        RuntimeError: If the listing cannot be read.
    """
    if not cache.is_file():
        url = f"https://huggingface.co/api/datasets/earthflow/GAMUS"
        with urllib.request.urlopen(url, timeout=180) as response:
            cache.write_bytes(response.read())
    listing = json.loads(cache.read_text())
    index: dict[str, list[str]] = {}
    for sibling in listing.get("siblings", []):
        name = sibling.get("rfilename", "")
        if not name.endswith(".h5"):
            continue
        stem = name.split("/")[-1].rsplit("_", 1)[0]
        index.setdefault(stem, []).append(name)
    if not index:
        raise RuntimeError("GAMUS listing came back empty.")
    return index


def fetch_tiles(stems: Sequence[str], index: dict[str, list[str]], root: Path) -> list[str]:
    """Download a batch of tiles into the published layout.

    Args:
        stems: Tile stems to fetch.
        index: Output of :func:`gamus_index`.
        root: Directory to populate.

    Returns:
        The stems whose three files are all present afterwards.
    """
    def fetch_one(path: str) -> str | None:
        """Download one file, returning the path on failure."""
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 0:
            return None
        url = f"{GAMUS_REPO}/resolve/main/{path}"
        for attempt in range(FETCH_ATTEMPTS):
            # Timed out and retried, because a connection that stalls without
            # closing otherwise hangs the whole batch: two sockets out of 144
            # went quiet on the first attempt at this and stopped a 23-batch
            # run dead, with no error to show for it.
            temp = dest.with_suffix(dest.suffix + ".part")
            try:
                with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response, \
                        temp.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            except Exception as exc:                        # noqa: BLE001
                temp.unlink(missing_ok=True)
                logger.warning("%s: attempt %d failed (%s)", path, attempt + 1, exc)
                continue
            # Renamed only once complete, so a resumed run cannot mistake a
            # truncated file for a finished one.
            temp.replace(dest)
            return None
        return path

    wanted: list[str] = []
    candidates: list[str] = []
    for stem in stems:
        paths = index.get(stem, [])
        if len(paths) != 3:
            logger.warning("%s: not three files in the repo listing, skipped", stem)
            continue
        candidates.append(stem)
        wanted.extend(paths)

    # Six at a time. One at a time is bandwidth-bound at about a third of the
    # link, and the whole val split is ten gigabytes: serial fetching turned a
    # twenty-minute run into an hour.
    failed: set[str] = set()
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        for result in pool.map(fetch_one, wanted):
            if result:
                failed.add(result)
    return [stem for stem in candidates
            if not any(path in failed for path in index[stem])]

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
    parser.add_argument("--fetch-split", default=None, metavar="SPLIT",
                        help="Measure this frozen split end to end, downloading "
                             "each batch of tiles from the public GAMUS dataset "
                             "and deleting it again. Use when the split does not "
                             "fit on disk; --ground-truth is then only a scratch "
                             "location.")
    parser.add_argument("--batch-size", type=int, default=48, metavar="N",
                        help="Tiles held on disk at once in --fetch-split mode.")
    parser.add_argument("--max-tiles", type=int, default=None, metavar="N",
                        help="Stop after this many tiles of the split. Recorded "
                             "in the output, which states the coverage it has.")
    parser.add_argument("--baseline-against", default=None, metavar="JSON",
                        help="Score the constant-height oracle baseline instead "
                             "of the model, on the same tiles and the same "
                             "pixels as this completed run, fitting one "
                             "constant per city from its own statistics.")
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


def convert_available(root: Path, output_dir: Path) -> list[dict[str, str]]:
    """Convert a batch, skipping tiles the converter refuses.

    The converter rejects a tile whose labels use an encoding it does not
    know, which is the right default for a conversion run: silently
    reinterpreting an unknown value is how a dataset's semantics get lost.
    Over a whole split it cannot be fatal, though -- one NYC tile whose
    labels carry 255 would otherwise end a run of a thousand. Refused tiles
    are skipped and recorded, and the output states how many there were.

    Args:
        root: Downloaded GAMUS batch, in the published layout.
        output_dir: Where converted tiles go.

    Returns:
        One record per refused tile: its stem and why.
    """
    rejected: list[dict[str, str]] = []
    for triplet in discover_triplets(root):
        try:
            convert_tile(triplet, output_dir)
        except ConversionError as exc:
            logger.warning("%s: not converted (%s)", triplet.stem, exc)
            rejected.append({"stem": triplet.stem, "reason": str(exc)})
    return rejected

def oracle_constants(model_run: Path) -> dict[str, float]:
    """Fit a constant-height baseline per city from a completed model run.

    The constant is the pixel-weighted mean truth height over exactly the
    pixels that run scored, read from its per-tile statistics. Fitting on the
    split being scored makes this an **oracle** baseline -- the hardest
    constant to beat -- which is what PROJECT_CONTEXT 4.2 compared against and
    the only fair comparison for a method scored on the same pixels.

    Per city rather than one global constant, for the same reason the harness
    never pools cities: DC, NYC and PHL use three different nDSM conventions,
    and a single constant would flatter whichever city it happened to suit.

    Args:
        model_run: A class_error.json written by this tool.

    Returns:
        City to constant height in metres.

    Raises:
        RuntimeError: If the file carries no per-tile statistics.
    """
    document = json.loads(model_run.read_text())
    totals: dict[str, list[float]] = {}
    for tile in document.get("per_tile", []):
        overall = tile.get("overall")
        if not overall or tile.get("skipped_reason"):
            continue
        city = tile["city"]
        n = float(overall["n_pixels"])
        entry = totals.setdefault(city, [0.0, 0.0])
        entry[0] += overall["truth_mean"] * n
        entry[1] += n
    if not totals:
        raise RuntimeError(f"{model_run} has no per-tile statistics to fit on.")
    return {city: total / n for city, (total, n) in totals.items()}


def baseline_batch(
    stems: Sequence[str], truth: GamusGroundTruth, calibrator: GCPCalibrator,
    rule: MaskRule, splits: Any, notes: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Reproduce one batch's anchor masks, without running Stage 1.

    The baseline has to be scored on the same pixels as the model, which means
    excluding the same control points. Anchors are drawn from the masking
    rule's valid region with a seed derived from the tile stem, so they are
    reproducible from the ground truth alone -- no depth map, and no model.

    Args:
        stems: Tiles in this batch.
        truth: Ground truth for them.
        calibrator: Configured exactly as the model run was, for its seeding.
        rule: Masking rule.
        splits: Frozen splits, for recording which split each tile is in.
        notes: Per-tile provenance, appended to in place.

    Returns:
        Anchor mask per stem.
    """
    anchors: dict[str, np.ndarray] = {}
    for stem in stems:
        tile = truth.load(stem)
        eligible = apply_mask(tile.ndsm, tile.labels, rule).valid
        if not eligible.any():
            logger.warning("%s: nothing eligible, skipped", stem)
            continue
        chosen = sample_anchors(
            eligible, calibrator.n_anchors, calibrator.strategy,
            seed=calibrator._seed_for(stem),           # noqa: SLF001
        )
        anchors[stem] = chosen.mask
        notes.append({"stem": stem, "city": tile.city, "split": split_of(splits, stem)})
        logger.info("  %s (%s): anchors reproduced", stem, tile.city)
    return anchors

def measure_batch(
    stems: Sequence[str], truth: GamusGroundTruth, truth_dir: Path,
    config: Any, model: DepthAnythingV2, calibrator: GCPCalibrator,
    rule: MaskRule, splits: Any, notes: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """Run Stage 1 and Tier C over one batch of tiles.

    Args:
        stems: Tiles in this batch.
        truth: Ground truth for them.
        truth_dir: Where their imagery sits beside the ground truth.
        config: Stage 1 config.
        model: The loaded depth model.
        calibrator: Tier C calibrator.
        rule: Masking rule; its valid region is what anchors may be drawn from.
        splits: Frozen splits, for recording which split each tile is in.
        notes: Per-tile provenance, appended to in place.

    Returns:
        Calibrated heights and anchor masks per stem, or None if the batch
        produced nothing.
    """
    heights: dict[str, np.ndarray] = {}
    anchors: dict[str, np.ndarray] = {}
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
        logger.info("  %s (%s): calibrated", stem, tile.city)
        notes.append({
            "stem": stem,
            "city": tile.city,
            "split": split_of(splits, stem),
            "transform": calibration.transform.to_dict(),
            "fallback_reason": calibration.fallback_reason,
        })
    return (heights, anchors) if heights else None

def main(argv: list[str] | None = None) -> int:
    """Run the measurement.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit code.
    """
    # Timestamped: a staged run over a whole split takes long enough that the
    # log is also the record of how long each batch cost.
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)

    truth_dir = Path(args.ground_truth).expanduser()
    stage_h5 = truth_dir / "_h5"
    stage_gt = truth_dir / "_tiles"
    fetch_index: dict[str, list[str]] | None = None

    splits = None
    if args.splits and Path(args.splits).is_file():
        splits = load_splits(args.splits)

    if args.fetch_split:
        if splits is None:
            logger.error("--fetch-split needs the frozen splits file.")
            return EXIT_FAILURE
        truth_dir.mkdir(parents=True, exist_ok=True)
        stems = list(splits.stems(args.fetch_split))
        fetch_index = gamus_index(truth_dir / "gamus_listing.json")
        logger.info("%s split: %d tile(s), fetched %d at a time",
                    args.fetch_split, len(stems), args.batch_size)
    else:
        if not truth_dir.is_dir():
            logger.error("Ground-truth directory not found: %s", truth_dir)
            return EXIT_FAILURE
        stems = args.tiles or discover_stems(truth_dir)
    if args.max_tiles:
        stems = stems[:args.max_tiles]
    if not stems:
        logger.error("No tiles found in %s", truth_dir)
        return EXIT_FAILURE

    baseline = None
    config = load_config(args.config)
    if args.model_size:
        config = dataclasses.replace(config, model_size=args.model_size)
    if args.baseline_against:
        # The baseline needs no depth map, so no checkpoint is loaded: it is
        # the ground truth's own mean, scored on the model's pixels.
        baseline = oracle_constants(Path(args.baseline_against).expanduser())
        logger.info("Oracle constants per city: %s",
                    {c: round(v, 3) for c, v in baseline.items()})
        model = None
    else:
        device = select_device(config.device)
        logger.info("Device %s, checkpoint %s", device.kind, config.model_size)
        model = DepthAnythingV2(config, device)

    truth = None if fetch_index is not None else GamusGroundTruth(truth_dir)

    rule = MaskRule()
    calibrator = GCPCalibrator(
        n_anchors=args.anchors, strategy=args.strategy, fitter_name=args.fitter,
    )

    report = EvaluationReport(mask_rule=rule)
    tile_notes: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for start in range(0, len(stems), args.batch_size):
        batch = stems[start:start + args.batch_size]
        if fetch_index is not None:
            shutil.rmtree(stage_h5, ignore_errors=True)
            shutil.rmtree(stage_gt, ignore_errors=True)
            batch = fetch_tiles(batch, fetch_index, stage_h5)
            if not batch:
                continue
            rejected.extend(convert_available(stage_h5, stage_gt))
            refused = {r["stem"] for r in rejected}
            batch = [stem for stem in batch if stem not in refused]
            if not batch:
                continue
            truth_dir = stage_gt
            truth = GamusGroundTruth(truth_dir)
        logger.info("batch %d-%d of %d", start + 1, start + len(batch), len(stems))
        if baseline is not None:
            anchors = baseline_batch(batch, truth, calibrator, rule, splits, tile_notes)
            if not anchors:
                continue
            heights = {}

            def predictor(stem: str, shape: tuple[int, int],
                          _city: Any = truth) -> Prediction:
                """Return this tile's city's constant, everywhere."""
                city = _city.load(stem).city
                constant = ConstantPredictor(
                    value=baseline[city], name=f"oracle-constant-{city}",
                    fitted_on="the same val pixels this is scored on")
                return constant.predict(stem, shape)
        else:
            measured = measure_batch(batch, truth, truth_dir, config, model, calibrator,
                                     rule, splits, tile_notes)
            if measured is None:
                continue
            heights, anchors = measured

            def predictor(stem: str, shape: tuple[int, int],
                          _heights: dict[str, np.ndarray] = heights) -> Prediction:
                """Return the calibrated heights for a tile."""
                return Prediction(_heights[stem], "metres", stem,
                                  producer=f"Tier C GCP ({args.anchors} anchors)")

        try:
            # One report per batch, then merged: the tiles carry their own
            # accumulators, so pooling them here is the harness's own
            # aggregation over the whole split, not an average of averages.
            batch_report = evaluate(
                predictor, truth, list(anchors if baseline is not None else heights), rule,
                producer=("oracle constant-height baseline, one constant per "
                          "city, fitted on the scored pixels"
                          if baseline is not None else
                          f"Tier C GCP, {args.anchors} anchors, {args.strategy}, "
                          f"{args.fitter}"),
                exclude_pixels=lambda stem, _a=anchors: _a[stem],
            )
        except ValidationError as exc:
            logger.error("Evaluation failed: %s", exc)
            return EXIT_FAILURE
        report.tiles.extend(batch_report.tiles)

    if fetch_index is not None:
        shutil.rmtree(stage_h5, ignore_errors=True)
        shutil.rmtree(stage_gt, ignore_errors=True)
    if not report.tiles:
        logger.error("No tile could be calibrated; nothing to measure.")
        return EXIT_FAILURE

    document = report.to_dict()

    # Coverage, and the sentence describing it, both derived from what ran.
    scored = [t for t in tile_notes]
    by_split: dict[str, int] = {}
    for note in scored:
        by_split[note["split"] or "unknown"] = by_split.get(note["split"] or "unknown", 0) + 1
    totals = {}
    if splits is not None:
        for name in sorted(by_split):
            try:
                totals[name] = len(splits.stems(name))
            except Exception:                              # pragma: no cover
                continue
    coverage = {
        "tiles_measured": len(scored),
        # Tiles the converter refused, so the gap between the split's size and
        # what was measured is visible rather than inferred.
        "tiles_not_converted": [r["stem"] for r in rejected],
        "tiles_by_split": by_split,
        "split_sizes": totals,
        "splits_file": str(args.splits) if splits is not None else None,
    }
    parts = []
    for name in sorted(by_split):
        total = totals.get(name)
        parts.append(f"{by_split[name]} of the {total:,} tiles in the {name} split"
                     if total else f"{by_split[name]} {name} tile(s)")
    whole = all(totals.get(k) == v for k, v in by_split.items()) and bool(totals)
    sample_caveat = (
        f"Measured on {' and '.join(parts)}"
        + ("." if whole else ", which is a sample of it; each figure's pixel "
                            "count states the coverage it has.")
    )

    document["provenance"] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "produced_by": "tools/measure_class_error.py",
        "pipeline": "Stage 1 Depth Anything V2 -> Tier C GCP -> validation harness",
        "stage1": model.provenance() if model is not None else None,
        "baseline": None if baseline is None else {
            "kind": "constant height, one per city",
            "constants_m": {city: round(v, 6) for city, v in baseline.items()},
            "fitted_on": ("the pixel-weighted mean truth height over exactly the "
                          "pixels the model run scored, read from its per-tile "
                          "statistics -- an ORACLE constant, fitted on the split "
                          "it is scored on, which is the hardest constant to beat"),
            "model_run": str(args.baseline_against),
            "anchors_excluded": ("the same control points the model run excluded, "
                                 "reproduced from the tile stem's seed"),
        },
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
        # Coverage, derived from the run and the frozen splits file rather
        # than described in prose: the panel prints these, so a number that
        # drifted from the run would be the same failure as a hardcoded one.
        "coverage": coverage,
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
            "sample": sample_caveat,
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
