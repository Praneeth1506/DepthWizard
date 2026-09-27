"""Which pixels and which tiles count, and why.

GAMUS ground truth is not uniformly trustworthy. A full-dataset scan of the
nDSM rasters found values that behave like fill rather than terrain -- most
visibly Washington DC tiles where a large share of pixels sit at exactly
-5.000 m. Scoring against those pixels does not measure a method's accuracy, it
measures how well it predicts a fill constant.

Masking is therefore not a detail: it changes every number the harness emits.
So the rule is an explicit, configurable, serialisable object, and every result
records both the rule that was applied and how many pixels each clause removed.
**A metric reported without its masking rule is not reproducible**, so the
harness never emits one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

__all__ = ["MaskRule", "MaskOutcome", "apply_mask", "UNLABELED_CLASS"]

#: GAMUS labels are 1-indexed: 1=ground ... 6=tree. 0 is unlabeled/ignore and
#: is excluded from per-class metrics by default.
UNLABELED_CLASS: int = 0


@dataclass(frozen=True)
class MaskRule:
    """Which pixels to drop, and when to drop a whole tile.

    Attributes:
        fill_values: Exact nDSM values treated as fill rather than terrain.
            Defaults to ``(-5.0,)``, the value the DC tiles floor at.
        mask_tile_min_if_fraction_above: If the tile's minimum value occupies
            more than this share of pixels, treat every pixel at that minimum
            as fill too. This is the generic clause: it catches a city-specific
            floor whose value we never enumerated, which matters because the
            three GAMUS cities were demonstrably processed differently.
            **It only fires for a negative minimum** -- see
            :attr:`floor_must_be_negative`.
        floor_must_be_negative: Restrict the generic clause to negative floors.
            On by default, and it matters more than it sounds: a large share of
            pixels at exactly 0.000 is *normal* (it is ground level, and about
            23% of a typical DC tile). Treating that as fill would discard real
            terrain and bias every metric upward. 0.000 is genuinely ambiguous
            between "ground" and "no data" and GAMUS gives no way to tell them
            apart, so the harness records the ambiguity rather than acting on
            it.
        exclude_unlabeled: Drop class-0 pixels. On by default -- they have no
            class, so they cannot appear in a per-class breakdown, and counting
            them only in the aggregate would make the aggregate disagree with
            the parts.
        mask_negative: Drop all negative heights. Off by default: NYC's small
            negatives look like genuine LiDAR noise around ground level, not
            fill, and discarding them would bias the ground class upward.
        exclude_tile_if_masked_fraction_above: Skip a tile entirely when this
            share of its pixels is invalid *ground truth*. A mostly-fill tile
            is not a hard example, it is an absent one. Unlabeled pixels are
            deliberately **not** counted towards this: a tile with poor label
            coverage still has perfectly good nDSM, so it should still be
            scored overall even though it contributes less per-class.
        min_valid_pixels: Skip a tile left with fewer valid pixels than this.
    """

    fill_values: tuple[float, ...] = (-5.0,)
    mask_tile_min_if_fraction_above: float = 0.02
    floor_must_be_negative: bool = True
    exclude_unlabeled: bool = True
    mask_negative: bool = False
    exclude_tile_if_masked_fraction_above: float = 0.20
    min_valid_pixels: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form for the results file."""
        payload = asdict(self)
        payload["fill_values"] = list(self.fill_values)
        return payload

    def describe(self) -> str:
        """Return a one-line human summary for the readable report."""
        parts = [f"fill={list(self.fill_values)}"]
        parts.append(f"tile-min-if>{self.mask_tile_min_if_fraction_above:.0%}")
        if self.exclude_unlabeled:
            parts.append("drop class 0")
        if self.mask_negative:
            parts.append("drop negatives")
        if self.floor_must_be_negative:
            parts.append("floor clause negative-only")
        parts.append(
            f"exclude tile if >{self.exclude_tile_if_masked_fraction_above:.0%} "
            "invalid ground truth"
        )
        return ", ".join(parts)


@dataclass
class MaskOutcome:
    """The result of applying a :class:`MaskRule` to one tile.

    Attributes:
        valid: Boolean array, ``True`` where a pixel counts.
        n_total: Total pixels in the tile.
        removed: Pixels removed, broken down by clause. The breakdown is
            attributed in order and is non-overlapping, so the counts sum to
            the number removed.
        excluded: Whether the tile should be skipped entirely.
        exclusion_reason: Why, if so.
        invalid_fraction: Share of pixels removed because the *ground truth*
            there is unusable (fill, floor, non-finite). Distinct from
            :attr:`masked_fraction`, which also includes unlabeled pixels.
    """

    valid: np.ndarray
    n_total: int
    removed: dict[str, int] = field(default_factory=dict)
    excluded: bool = False
    exclusion_reason: str | None = None
    invalid_fraction: float = 0.0

    @property
    def n_valid(self) -> int:
        """Number of pixels that survived masking."""
        return int(self.valid.sum())

    @property
    def masked_fraction(self) -> float:
        """Share of the tile removed by masking."""
        return float(1.0 - self.n_valid / self.n_total) if self.n_total else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "n_total": self.n_total,
            "n_valid": self.n_valid,
            "masked_fraction": round(self.masked_fraction, 6),
            "invalid_ground_truth_fraction": round(self.invalid_fraction, 6),
            "removed": dict(self.removed),
            "excluded": self.excluded,
            "exclusion_reason": self.exclusion_reason,
        }


def apply_mask(
    truth: np.ndarray,
    labels: np.ndarray | None,
    rule: MaskRule,
    extra_exclude: np.ndarray | None = None,
) -> MaskOutcome:
    """Decide which pixels of one tile count, and whether the tile counts.

    Clauses are applied in order and each one's count is attributed only to the
    pixels it was the first to remove, so the per-clause numbers add up and
    none is double-counted.

    Args:
        truth: Ground-truth nDSM in metres, shape ``(H, W)``.
        labels: Semantic labels, same shape, or ``None`` if unavailable (in
            which case the unlabeled clause cannot be applied).
        rule: The rule to apply.
        extra_exclude: Optional boolean mask of pixels the caller must not
            have scored -- in practice, the control points a calibration used
            to fit its transform. Those pixels are trivially well predicted by
            a transform they helped choose, so scoring them would inflate the
            result by construction. Counted separately as ``fitting_points``
            so the exclusion is visible in the report, and deliberately **not**
            counted towards tile exclusion: using anchors is normal operation,
            not damaged ground truth.

    Returns:
        A :class:`MaskOutcome`.

    Raises:
        ValueError: If ``labels`` is given with a different shape to ``truth``.
    """
    if labels is not None and labels.shape != truth.shape:
        raise ValueError(
            f"labels shape {labels.shape} does not match truth {truth.shape}."
        )

    valid = np.isfinite(truth)
    outcome = MaskOutcome(valid=valid, n_total=int(truth.size))
    outcome.removed["non_finite"] = int((~valid).sum())

    def drop(condition: np.ndarray, name: str) -> None:
        """Remove pixels matching ``condition``, crediting only new removals."""
        newly = condition & valid
        count = int(newly.sum())
        if count:
            valid[newly] = False
        outcome.removed[name] = count

    drop(np.isin(truth, np.asarray(rule.fill_values, dtype=truth.dtype)),
         "fill_value")

    minimum = float(truth.min()) if truth.size else 0.0
    at_min = truth == minimum
    min_fraction = float(at_min.sum() / truth.size) if truth.size else 0.0
    floor_eligible = (minimum < 0.0) or not rule.floor_must_be_negative
    if floor_eligible and min_fraction > rule.mask_tile_min_if_fraction_above:
        drop(at_min, "tile_min_floor")
    else:
        outcome.removed["tile_min_floor"] = 0

    if rule.mask_negative:
        drop(truth < 0, "negative")
    else:
        outcome.removed["negative"] = 0

    if rule.exclude_unlabeled and labels is not None:
        drop(labels == UNLABELED_CLASS, "unlabeled")
    else:
        outcome.removed["unlabeled"] = 0

    if extra_exclude is not None:
        if extra_exclude.shape != truth.shape:
            raise ValueError(
                f"extra_exclude shape {extra_exclude.shape} does not match "
                f"truth {truth.shape}."
            )
        drop(extra_exclude, "fitting_points")
    else:
        outcome.removed["fitting_points"] = 0

    # Exclusion considers only ground-truth invalidity, never label coverage.
    invalid = sum(
        outcome.removed.get(key, 0)
        for key in ("non_finite", "fill_value", "tile_min_floor", "negative")
    )
    outcome.invalid_fraction = (
        float(invalid / outcome.n_total) if outcome.n_total else 0.0
    )
    if outcome.invalid_fraction > rule.exclude_tile_if_masked_fraction_above:
        outcome.excluded = True
        outcome.exclusion_reason = (
            f"{outcome.invalid_fraction:.1%} of pixels are invalid ground "
            f"truth (fill/floor/non-finite), above the "
            f"{rule.exclude_tile_if_masked_fraction_above:.0%} threshold"
        )
    elif outcome.n_valid < rule.min_valid_pixels:
        outcome.excluded = True
        outcome.exclusion_reason = (
            f"only {outcome.n_valid} valid pixels, below the minimum of "
            f"{rule.min_valid_pixels}"
        )
    return outcome
