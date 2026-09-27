"""Wire Tier C's GCP path into the validation harness.

Keeps the circularity guard in one place: the eligible region for anchors and
the pixels excluded from scoring are derived from the same masking rule, so
they cannot drift apart.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from validation import GamusGroundTruth, MaskRule, Prediction, apply_mask, evaluate
from validation.harness import EvaluationReport

from .errors import CalibrationError
from .gcp import GCPCalibration, GCPCalibrator

__all__ = ["TierCResult", "evaluate_gcp"]


@dataclass
class TierCResult:
    """A Tier C evaluation run.

    Attributes:
        report: The harness scorecard.
        calibrations: Per-tile calibration records.
        calibrator: The configuration used.
    """

    report: EvaluationReport
    calibrations: dict[str, GCPCalibration]
    calibrator: GCPCalibrator

    def transform_summary(self) -> dict[str, Any]:
        """Summarise the fitted transforms across tiles.

        Returns:
            Scale/offset statistics. A wildly varying scale across tiles is
            itself informative: it means no single global transform would have
            worked, which is the premise of the whole tier.
        """
        scales, offsets, anchor_rmse = [], [], []
        for cal in self.calibrations.values():
            coefficients = cal.transform.coefficients
            if len(coefficients) == 2:
                scales.append(coefficients[0])
                offsets.append(coefficients[1])
            value = cal.transform.diagnostics.get("anchor_rmse")
            if value is not None:
                anchor_rmse.append(value)
        def stats(values: list[float]) -> dict[str, float] | None:
            """Min/median/max of a list, or None when empty."""
            if not values:
                return None
            array = np.asarray(values, dtype=np.float64)
            return {
                "min": float(array.min()), "median": float(np.median(array)),
                "max": float(array.max()), "std": float(array.std()),
            }
        return {"scale": stats(scales), "offset": stats(offsets),
                "anchor_fit_rmse": stats(anchor_rmse)}


def _stage1_config(depth_dir: Path, stem: str) -> dict[str, Any] | None:
    """Read the Stage 1 config that produced a depth map, if the sidecar exists.

    Tile size changes Stage 1's output values, so a Tier C number is only
    comparable to another one made with the same Stage 1 settings.

    Args:
        depth_dir: Directory holding Stage 1 outputs.
        stem: Tile identifier.

    Returns:
        The recorded config, or ``None`` if no sidecar is present.
    """
    sidecar = depth_dir / f"{stem}_stage1.json"
    if not sidecar.is_file():
        return None
    try:
        return json.loads(sidecar.read_text(encoding="utf-8")).get("config")
    except json.JSONDecodeError:
        return None


def evaluate_gcp(
    depth_dir: str | Path,
    ground_truth: GamusGroundTruth,
    stems: Sequence[str],
    calibrator: GCPCalibrator,
    mask_rule: MaskRule | None = None,
    split_name: str = "val",
) -> TierCResult:
    """Calibrate and score every tile in ``stems``.

    Args:
        depth_dir: Directory of Stage 1 ``<stem>_depth.npy`` outputs.
        ground_truth: Converted GAMUS ground truth.
        stems: Tiles to evaluate.
        calibrator: Tier C configuration.
        mask_rule: Masking rule; defaults to :class:`MaskRule`.
        split_name: Recorded in provenance, so a val run is never mistaken for
            a test run.

    Returns:
        The :class:`TierCResult`.

    Raises:
        CalibrationError: If a tile has no Stage 1 depth map.
    """
    directory = Path(depth_dir).expanduser()
    rule = mask_rule or MaskRule()
    calibrations: dict[str, GCPCalibration] = {}
    configs: list[dict[str, Any]] = []

    def predictor(stem: str, shape: tuple[int, int]) -> Prediction:
        """Calibrate one tile and return its absolute-height prediction."""
        depth_path = directory / f"{stem}_depth.npy"
        if not depth_path.is_file():
            raise CalibrationError(
                f"No Stage 1 depth map for {stem}: {depth_path}",
                "Run run_stage1.py over this tile's RGB first.",
            )
        depth = np.load(depth_path)
        tile = ground_truth.load(stem)

        # Anchors may only come from pixels whose ground truth is usable.
        # Labels are deliberately not passed: an unlabeled pixel still has a
        # valid height and makes a perfectly good survey point.
        eligible = apply_mask(tile.ndsm, None, rule).valid
        calibration = calibrator.calibrate(depth, tile.ndsm, eligible, stem)
        calibrations[stem] = calibration

        config = _stage1_config(directory, stem)
        if config and config not in configs:
            configs.append(config)

        return Prediction(
            values=calibration.height_map,
            units="metres",          # calibrated, so metric scoring is valid
            stem=stem,
            producer=f"tier-c gcp n={calibrator.n_anchors} "
                     f"{calibrator.strategy}/{calibrator.fitter_name}",
            stage1_config=config,
        )

    report = evaluate(
        predictor, ground_truth, stems, rule,
        producer=f"Stage 2 Tier C (GCP): {calibrator.n_anchors} anchors, "
                 f"{calibrator.strategy}, {calibrator.fitter_name}",
        extra_provenance={
            "stage2": calibrator.to_dict(),
            "split_evaluated": split_name,
            "stage1_depth_dir": str(directory),
        },
        exclude_pixels=lambda stem: calibrations[stem].anchor_mask
        if stem in calibrations else None,
    )
    return TierCResult(report=report, calibrations=calibrations, calibrator=calibrator)
