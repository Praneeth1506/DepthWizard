#!/usr/bin/env python3
r"""Command-line entry point for the validation harness.

Examples:
    Score the constant baseline on the frozen validation split::

        python run_validation.py --ground-truth sample_data \\
            --splits configs/eval_splits.json --split val --baseline

    Score a directory of predicted height maps (must be in metres)::

        python run_validation.py --ground-truth sample_data \\
            --predictions outputs/rdah/ --units metres --producer "rdah-net ckptA"

Exit codes:
    ``0`` success, ``2`` the run could not start or a prediction was rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from validation import (  # noqa: E402
    ConstantPredictor,
    GamusGroundTruth,
    MaskRule,
    Prediction,
    ValidationError,
    evaluate,
    load_prediction,
    load_splits,
)

EXIT_OK = 0
EXIT_FAILURE = 2


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="run_validation.py",
        description=(
            "Score predicted height maps against GAMUS ground truth. Reports "
            "per-city and per-class metrics; never a pooled headline."
        ),
    )
    parser.add_argument("--ground-truth", required=True, metavar="DIR",
                        help="Directory of converted GAMUS tiles (tools/gamus_convert.py).")
    parser.add_argument("--splits", default=None, metavar="JSON",
                        help="Frozen split file (configs/eval_splits.json).")
    parser.add_argument("--split", default="val", help="Which split to evaluate.")
    parser.add_argument("--tiles", nargs="+", default=None,
                        help="Explicit tile stems, instead of a split.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline", action="store_true",
                        help="Score the constant-height baseline instead of a model.")
    source.add_argument("--predictions", metavar="DIR",
                        help="Directory of <stem>_pred.npy predicted height maps.")
    parser.add_argument("--units", choices=("metres", "relative"), default=None,
                        help="Units of the predictions. Required with --predictions; "
                             "'relative' is rejected by design.")
    parser.add_argument("--producer", default=None,
                        help="Label for what produced the predictions.")
    parser.add_argument("--fit-baseline-on", default="train", metavar="SPLIT",
                        help="Split to fit the constant baseline on (default: train). "
                             "Fitting on the scored split makes it an oracle.")
    parser.add_argument("--output", default=None, metavar="JSON",
                        help="Write the machine-readable report here.")
    parser.add_argument("--exclude-above", type=float, default=None, metavar="FRAC",
                        help="Exclude a tile when more than this share of its pixels "
                             "is masked (default: 0.20).")
    parser.add_argument("--mask-negative", action="store_true",
                        help="Also mask negative heights (off by default).")
    parser.add_argument("--fill-values", nargs="*", type=float, default=None,
                        metavar="V",
                        help="Exact nDSM values treated as fill rather than terrain "
                             "(default: -5.0). Pass with no values to disable.")
    parser.add_argument("--floor-fraction", type=float, default=None, metavar="FRAC",
                        help="Treat a repeated tile minimum as fill when it exceeds "
                             "this share of pixels (default: 0.02).")
    parser.add_argument("--allow-zero-floor", action="store_true",
                        help="Let the floor clause fire on a zero/positive minimum. "
                             "Off by default: exactly 0.000 is ground level and "
                             "masking it would discard real terrain.")
    parser.add_argument("--min-valid-pixels", type=int, default=None, metavar="N",
                        help="Skip a tile left with fewer valid pixels than this "
                             "(default: 10000).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the harness and print a readable summary.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        truth = GamusGroundTruth(args.ground_truth)
        available = set(truth.available())

        if args.tiles:
            stems = list(args.tiles)
        elif args.splits:
            splits = load_splits(args.splits)
            stems = [s for s in splits.stems(args.split) if s in available]
            if not stems:
                raise ValidationError(
                    f"None of the {len(splits.stems(args.split))} tiles in split "
                    f"'{args.split}' are present in {args.ground_truth}.",
                    "Convert the tiles for that split, or pass --tiles with "
                    "stems you have locally.",
                )
        else:
            stems = sorted(available)

        overrides: dict[str, object] = {}
        if args.exclude_above is not None:
            overrides["exclude_tile_if_masked_fraction_above"] = args.exclude_above
        if args.mask_negative:
            overrides["mask_negative"] = True
        if args.fill_values is not None:
            overrides["fill_values"] = tuple(args.fill_values)
        if args.floor_fraction is not None:
            overrides["mask_tile_min_if_fraction_above"] = args.floor_fraction
        if args.allow_zero_floor:
            overrides["floor_must_be_negative"] = False
        if args.min_valid_pixels is not None:
            overrides["min_valid_pixels"] = args.min_valid_pixels
        rule = MaskRule(**overrides)  # type: ignore[arg-type]

        if args.baseline:
            fit_stems = stems
            note = "fitted on the split being scored (ORACLE baseline)"
            if args.splits:
                splits = load_splits(args.splits)
                candidates = [s for s in splits.stems(args.fit_baseline_on) if s in available]
                if candidates:
                    fit_stems = candidates
                    note = f"fitted on split '{args.fit_baseline_on}'"
            baseline = ConstantPredictor.from_tiles(truth, fit_stems, rule)
            predictor = baseline.predict
            producer = args.producer or f"constant baseline ({note})"
        else:
            if args.units is None:
                raise ValidationError(
                    "--units is required with --predictions.",
                    "Pass --units metres for a calibrated height map. Relative "
                    "depth cannot be scored here.",
                )
            directory = Path(args.predictions).expanduser()

            def predictor(stem: str, shape: tuple[int, int]) -> Prediction:
                """Load the prediction for one tile from the directory."""
                for pattern in (f"{stem}_pred.npy", f"{stem}_depth.npy", f"{stem}.npy"):
                    candidate = directory / pattern
                    if candidate.is_file():
                        return load_prediction(candidate, args.units, stem, args.producer)
                raise ValidationError(
                    f"No prediction found for {stem} in {directory} "
                    f"(looked for {stem}_pred.npy, {stem}_depth.npy, {stem}.npy)."
                )

            producer = args.producer or f"predictions in {directory}"

        report = evaluate(predictor, truth, stems, rule, producer)
    except ValidationError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    print(report.summary())
    if args.output:
        destination = Path(args.output).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report.to_dict(), indent=2) + "\n",
                               encoding="utf-8")
        print(f"\nMachine-readable report -> {destination}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
