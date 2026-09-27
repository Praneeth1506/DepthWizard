"""The scorecard: evaluate predicted height maps against GAMUS ground truth.

Design decisions that are not negotiable, because each one prevents a specific
way of producing a number that looks fine and is not:

* **No pooled cross-city headline.** DC, NYC and PHL were demonstrably
  processed differently, so a single pooled figure averages three ground-truth
  conventions. A pooled number is emitted only in its own block, carrying the
  caveat inline.
* **Per-class breakdown is the deliverable**, not the aggregate. The rubric asks
  for stability across landscape types.
* **Masking is recorded, always.** Every result carries the rule that produced
  it and how many pixels each clause removed.
* **Relative predictions are refused**, not silently scored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .dataset import GAMUS_CLASS_NAMES, GamusGroundTruth
from .errors import ValidationError
from .masking import UNLABELED_CLASS, MaskOutcome, MaskRule, apply_mask
from .metrics import MetricAccumulator, MetricResult
from .predictions import Prediction

__all__ = ["EvaluationReport", "TileResult", "evaluate", "RESULT_SCHEMA_VERSION"]

RESULT_SCHEMA_VERSION = "1.0"

#: Below this many pixels a per-tile per-class metric is too noisy to act on.
MIN_CLASS_PIXELS: int = 1_000

#: Minimum pixels before an aggregated per-city, per-class metric is reported
#: as a number at all.
#:
#: Justified rather than round: GAMUS is 0.33 m/px, so 100,000 pixels is about
#: 1.1 hectares of that land cover. Below roughly that, a per-class RMSE is
#: measuring a handful of individual objects rather than a land-cover class,
#: and because terrain is strongly spatially autocorrelated the effective
#: sample size is far smaller than the pixel count suggests.
#:
#: This is not hypothetical. Measured over 30 tiles per city: DC's water class
#: has 7,460 valid pixels (0.03%, ~249 per tile) and NYC's ground class has
#: 188,304 (0.60%) against 12-24% in the other cities. Reporting an RMSE for
#: DC/water would look like a measurement and would not be one.
MIN_AGGREGATE_CLASS_PIXELS: int = 100_000

#: Attached to any cross-city aggregate this harness emits.
POOLED_CAVEAT: str = (
    "POOLED ACROSS CITIES - READ BEFORE QUOTING. DC, NYC and PHL nDSM rasters "
    "use three different conventions (DC has an exact fill floor, NYC has "
    "unclipped fractional negatives, PHL has neither). A pooled figure "
    "averages three ground-truth conventions and is weighted by whichever city "
    "contributed most pixels. Use the per-city numbers as the headline."
)


@dataclass
class TileResult:
    """Everything computed for one tile.

    Per-tile results are retained rather than collapsed into aggregates so that
    failure cases can be found afterwards -- which is most of the value of
    having a harness at all.
    """

    stem: str
    city: str
    overall: MetricResult | None
    per_class: dict[int, MetricResult]
    mask: MaskOutcome
    unlabeled_pixels: int
    producer: str | None = None
    stage1_config: dict[str, Any] | None = None
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""
        return {
            "stem": self.stem,
            "city": self.city,
            "skipped_reason": self.skipped_reason,
            "mask": self.mask.to_dict(),
            "unlabeled_pixels": self.unlabeled_pixels,
            "overall": self.overall.to_dict() if self.overall else None,
            "per_class": {
                GAMUS_CLASS_NAMES[k]: v.to_dict() for k, v in sorted(self.per_class.items())
            },
            "producer": self.producer,
            "stage1_config": self.stage1_config,
        }


@dataclass
class EvaluationReport:
    """The complete scorecard for one evaluation run."""

    tiles: list[TileResult] = field(default_factory=list)
    mask_rule: MaskRule = field(default_factory=MaskRule)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def scored(self) -> list[TileResult]:
        """Tiles that were actually scored."""
        return [t for t in self.tiles if t.skipped_reason is None]

    def _aggregate(self, tiles: Sequence[TileResult]) -> dict[str, Any]:
        """Pool metrics over a set of tiles, overall and per class."""
        overall = MetricAccumulator()
        per_class: dict[int, MetricAccumulator] = {}
        for tile in tiles:
            if tile.overall is None:
                continue
            overall.merge(tile._acc_overall)  # type: ignore[attr-defined]
            for cls, acc in tile._acc_class.items():  # type: ignore[attr-defined]
                per_class.setdefault(cls, MetricAccumulator()).merge(acc)
        tiles_with_class: dict[int, int] = {}
        for tile in tiles:
            for cls in getattr(tile, "_acc_class", {}):
                tiles_with_class[cls] = tiles_with_class.get(cls, 0) + 1

        reported, insufficient = {}, {}
        for cls, acc in sorted(per_class.items()):
            entry = acc.result().to_dict()
            entry["n_tiles_containing"] = tiles_with_class.get(cls, 0)
            if acc.n >= MIN_AGGREGATE_CLASS_PIXELS:
                reported[GAMUS_CLASS_NAMES[cls]] = entry
            else:
                # Deliberately NOT given rmse/mae/correlation values: a number
                # here would read as a measurement. Only the coverage is shown.
                insufficient[GAMUS_CLASS_NAMES[cls]] = {
                    "n_pixels": entry["n_pixels"],
                    "n_tiles_containing": entry["n_tiles_containing"],
                    "reason": (
                        f"below the {MIN_AGGREGATE_CLASS_PIXELS:,}-pixel minimum "
                        "for a reportable per-class metric"
                    ),
                }
        return {
            "n_tiles": len(tiles),
            "overall": overall.result().to_dict(),
            "per_class": reported,
            "insufficient_coverage": insufficient,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the full machine-readable report."""
        scored = self.scored
        cities = sorted({t.city for t in scored})
        per_city = {
            city: self._aggregate([t for t in scored if t.city == city])
            for city in cities
        }
        pooled = self._aggregate(scored)
        pooled["caveat"] = POOLED_CAVEAT
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": self.provenance,
            "masking": {
                "rule": self.mask_rule.to_dict(),
                "description": self.mask_rule.describe(),
                "total_pixels_removed": {
                    key: sum(t.mask.removed.get(key, 0) for t in self.tiles)
                    for key in sorted({k for t in self.tiles for k in t.mask.removed})
                },
            },
            "tiles_evaluated": len(scored),
            "tiles_skipped": [
                {"stem": t.stem, "city": t.city, "reason": t.skipped_reason}
                for t in self.tiles if t.skipped_reason
            ],
            "per_city": per_city,
            "pooled_all_cities": pooled,
            "per_tile": [t.to_dict() for t in self.tiles],
        }

    def summary(self) -> str:
        """Render a readable summary.

        Returns:
            A plain-text scorecard leading with per-city numbers.
        """
        data = self.to_dict()
        lines: list[str] = []
        producer = self.provenance.get("producer") or "unknown"
        lines.append(f"Validation scorecard - producer: {producer}")
        lines.append(f"  masking: {self.mask_rule.describe()}")
        lines.append(
            f"  tiles scored: {data['tiles_evaluated']}, "
            f"skipped: {len(data['tiles_skipped'])}"
        )
        commit = (self.provenance.get("code") or {}).get("git_commit_short")
        if commit:
            lines.append(f"  code: {commit}")
        lines.append("")
        lines.append("PER-CITY (this is the headline; do not average these)")
        header = f"  {'city':<6} {'tiles':>6} {'pixels':>12} {'RMSE':>8} {'MAE':>8} {'corr':>7}"
        lines.append(header)
        for city, block in data["per_city"].items():
            o = block["overall"]
            lines.append(
                f"  {city:<6} {block['n_tiles']:>6} {o['n_pixels']:>12} "
                f"{_fmt(o['rmse']):>8} {_fmt(o['mae']):>8} {_fmt(o['correlation'], 3):>7}"
            )
        lines.append("")
        lines.append("PER-CLASS, WITHIN CITY (rubric: stability across landscape types)")
        for city, block in data["per_city"].items():
            lines.append(f"  {city}:")
            for name, m in block["per_class"].items():
                lines.append(
                    f"    {name:<16} n={m['n_pixels']:>10}  RMSE {_fmt(m['rmse']):>8}  "
                    f"MAE {_fmt(m['mae']):>8}  corr {_fmt(m['correlation'], 3):>7}"
                )
            for name, info in block["insufficient_coverage"].items():
                lines.append(
                    f"    {name:<16} n={info['n_pixels']:>10}  "
                    f"NOT REPORTED - insufficient coverage "
                    f"(in {info['n_tiles_containing']} tile(s))"
                )
        lines.append("")
        pooled_overall = data["pooled_all_cities"]["overall"]
        lines.append("POOLED (informational only)")
        lines.append(
            f"  RMSE {_fmt(pooled_overall['rmse'])}  MAE {_fmt(pooled_overall['mae'])}  "
            f"corr {_fmt(pooled_overall['correlation'], 3)}"
        )
        lines.append(f"  {POOLED_CAVEAT}")
        return "\n".join(lines)


def _fmt(value: float | None, places: int = 3) -> str:
    """Format a metric for the text summary, or ``n/a`` when undefined."""
    return "n/a" if value is None else f"{value:.{places}f}"


def evaluate(
    predictor: Callable[[str, tuple[int, int]], Prediction],
    ground_truth: GamusGroundTruth,
    stems: Sequence[str],
    mask_rule: MaskRule | None = None,
    producer: str | None = None,
    extra_provenance: dict[str, Any] | None = None,
    exclude_pixels: Callable[[str], np.ndarray | None] | None = None,
) -> EvaluationReport:
    """Score a predictor over a set of GAMUS tiles.

    Args:
        predictor: Called as ``predictor(stem, shape)`` and must return a
            :class:`Prediction`. This signature lets a file-backed method and
            the constant baseline go through exactly the same path.
        ground_truth: Converted GAMUS ground truth.
        stems: Tiles to evaluate.
        mask_rule: Masking rule; defaults to :class:`MaskRule`.
        producer: Label for what produced the predictions.
        extra_provenance: Additional provenance to record.
        exclude_pixels: Optional ``stem -> boolean mask`` of pixels that must
            not be scored for that tile. A calibrated predictor passes the
            control points it fitted on, so that the transform is never scored
            against the very pixels that chose it.

    Returns:
        The :class:`EvaluationReport`.

    Raises:
        ValidationError: If no tiles were requested.
        UnitsError: If any prediction is not in metres.
    """
    if not stems:
        raise ValidationError("No tiles to evaluate.")

    rule = mask_rule or MaskRule()
    report = EvaluationReport(mask_rule=rule)
    stage1_configs: list[dict[str, Any]] = []

    for stem in stems:
        tile = ground_truth.load(stem)
        prediction = predictor(stem, tile.shape)
        prediction.require_metres()

        if prediction.values.shape != tile.ndsm.shape:
            raise ValidationError(
                f"{stem}: prediction shape {prediction.values.shape} does not "
                f"match ground truth {tile.ndsm.shape}."
            )
        if prediction.stage1_config and prediction.stage1_config not in stage1_configs:
            stage1_configs.append(prediction.stage1_config)

        extra = exclude_pixels(stem) if exclude_pixels else None
        outcome = apply_mask(tile.ndsm, tile.labels, rule, extra)
        unlabeled = int((tile.labels == UNLABELED_CLASS).sum())

        if extra is not None and (outcome.valid & extra).any():
            # Belt and braces: the evaluation must never include a fitting
            # pixel, so this is checked rather than assumed.
            raise ValidationError(
                f"{stem}: {int((outcome.valid & extra).sum())} fitting point(s) "
                "survived masking and would have been scored. This would make "
                "the metric circular."
            )

        if outcome.excluded:
            report.tiles.append(TileResult(
                stem=stem, city=tile.city, overall=None, per_class={},
                mask=outcome, unlabeled_pixels=unlabeled,
                producer=prediction.producer, stage1_config=prediction.stage1_config,
                skipped_reason=outcome.exclusion_reason,
            ))
            continue

        valid = outcome.valid
        acc_overall = MetricAccumulator()
        acc_overall.update(prediction.values[valid], tile.ndsm[valid])

        acc_class: dict[int, MetricAccumulator] = {}
        per_class: dict[int, MetricResult] = {}
        for cls in sorted(GAMUS_CLASS_NAMES):
            if cls == UNLABELED_CLASS:
                continue
            selector = valid & (tile.labels == cls)
            count = int(selector.sum())
            if count == 0:
                continue
            acc = MetricAccumulator()
            acc.update(prediction.values[selector], tile.ndsm[selector])
            acc_class[cls] = acc
            if count >= MIN_CLASS_PIXELS:
                per_class[cls] = acc.result()

        result = TileResult(
            stem=stem, city=tile.city, overall=acc_overall.result(),
            per_class=per_class, mask=outcome, unlabeled_pixels=unlabeled,
            producer=prediction.producer, stage1_config=prediction.stage1_config,
        )
        # Carried for exact pooling; not part of the serialised form.
        result._acc_overall = acc_overall  # type: ignore[attr-defined]
        result._acc_class = acc_class  # type: ignore[attr-defined]
        report.tiles.append(result)

    from stage1_depth.provenance import environment_provenance, git_provenance

    report.provenance = {
        "producer": producer,
        "code": git_provenance(),
        "environment": environment_provenance(),
        "ground_truth_root": str(ground_truth.root),
        "ground_truth_manifest": (
            str(ground_truth.manifest_path)
            if ground_truth.manifest_path.is_file() else None
        ),
        "tiles_requested": list(stems),
        # Tile size changes Stage 1 output values, so it is a hyperparameter
        # affecting accuracy. Recording it prevents silently comparing a run
        # against one made with different Stage 1 settings.
        "stage1_configs_seen": stage1_configs,
        **(extra_provenance or {}),
    }
    return report
