"""Tier C, GCP path: anchor relative depth to metres using sparse control points.

The problem statement allows scale to be recovered from "sparse Ground Control
Points" -- a handful of surveyed locations whose true height is known. This
module simulates exactly that: it reads the GAMUS nDSM at a small number of
pixels, fits a transform from relative depth to height using **only** those
pixels, and applies it across the whole tile.

Two things make this honest rather than circular:

* The anchors are a tiny, explicitly recorded subset, and every pixel used for
  fitting is excluded from scoring (see :mod:`stage2_calibration.anchors`).
* Anchors are drawn only from pixels that survive masking, so a DC ``-5.000``
  fill pixel can never become a control point. One poisoned anchor out of five
  would wreck the fit.

What this cannot do, by construction: a single global transform maps each
relative-depth value to one height everywhere in the tile. It can fix scene
scale and offset. It cannot make a building vertical while the ground beside
it stays flat.
"""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .anchors import AnchorSet, AnchorStrategy, sample_anchors
from .errors import CalibrationError
from .fitters import FittedTransform, get_fitter

__all__ = ["GCPCalibration", "GCPCalibrator"]

logger = logging.getLogger("stage2_calibration.gcp")


@dataclass(frozen=True)
class GCPCalibration:
    """The result of calibrating one tile.

    Attributes:
        height_map: Calibrated absolute height in metres, tile-shaped.
        transform: The fitted transform.
        anchors: The control points used.
        stem: Tile identifier.
        fallback_reason: Set when the fitted transform was rejected and a
            constant was substituted. ``None`` on a normal fit.
    """

    height_map: np.ndarray
    transform: FittedTransform
    anchors: AnchorSet
    stem: str
    fallback_reason: str | None = None

    @property
    def anchor_mask(self) -> np.ndarray:
        """Boolean mask of pixels used for fitting, which must not be scored."""
        return self.anchors.mask

    def evaluation_mask(self, valid: np.ndarray) -> np.ndarray:
        """Remove the fitting pixels from a validity mask.

        Args:
            valid: Boolean mask of pixels that would otherwise be scored.

        Returns:
            The same mask with every anchor pixel cleared.
        """
        return valid & ~self.anchors.mask

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description (without the pixels)."""
        return {
            "stem": self.stem,
            "transform": self.transform.to_dict(),
            "anchors": self.anchors.to_dict(),
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class GCPCalibrator:
    """Fits a relative-depth to height transform from sparse control points.

    Attributes:
        n_anchors: Number of control points to use per tile.
        strategy: Anchor layout, see :mod:`stage2_calibration.anchors`.
        fitter_name: Key into :data:`stage2_calibration.fitters.FITTERS`.
        seed: Base seed; combined with the tile stem so different tiles get
            different anchors while a run stays reproducible.
    """

    n_anchors: int = 25
    strategy: AnchorStrategy = "stratified"
    fitter_name: str = "affine"
    seed: int = 0

    def calibrate(
        self,
        relative_depth: np.ndarray,
        truth_height: np.ndarray,
        eligible: np.ndarray,
        stem: str = "",
    ) -> GCPCalibration:
        """Calibrate one tile from sparse anchors.

        Args:
            relative_depth: Stage 1 output, unitless, tile-shaped.
            truth_height: Ground-truth nDSM in metres, same shape. Read **only
                at the anchor pixels** -- this is the simulated survey, not a
                dense supervision signal.
            eligible: Boolean mask of pixels that may be used as anchors.
                Callers pass the masking rule's valid region so that fill
                pixels cannot be selected.
            stem: Tile identifier, used for messages and per-tile seeding.

        Returns:
            The :class:`GCPCalibration`.

        Raises:
            CalibrationError: If the arrays disagree in shape.
            InsufficientAnchorsError: If too few eligible pixels exist.
        """
        if relative_depth.shape != truth_height.shape:
            raise CalibrationError(
                f"{stem}: relative depth {relative_depth.shape} and truth "
                f"{truth_height.shape} must have the same shape."
            )
        if eligible.shape != relative_depth.shape:
            raise CalibrationError(
                f"{stem}: eligible mask {eligible.shape} does not match the tile."
            )

        anchors = sample_anchors(
            eligible, self.n_anchors, self.strategy,
            seed=self._seed_for(stem),
        )
        anchor_depth = anchors.values(relative_depth)
        anchor_height = anchors.values(truth_height)
        fitter = get_fitter(self.fitter_name)
        transform = fitter.fit(anchor_depth, anchor_height)

        # Containment guard. A negative fit inverts depth-to-height entirely,
        # so the tile would render with roofs as pits. Observed on 5 of 45 val
        # tiles; the root cause is an open issue (see PROJECT_CONTEXT.md
        # section 4.3). Until it is understood, an inverted fit is rejected
        # rather than shipped.
        fallback_reason: str | None = None
        depth_range = (float(np.nanmin(relative_depth)), float(np.nanmax(relative_depth)))
        if transform.is_inverted(depth_range):
            constant = float(np.mean(anchor_height))
            logger.warning(
                "%s: REJECTED inverted fit (%s, coefficients=%s) -- it maps "
                "greater relative depth to LOWER height, which would render "
                "the scene inside out. Falling back to the constant %.3f m "
                "(mean of this tile's anchors). See PROJECT_CONTEXT.md 4.3.",
                stem or "<tile>", transform.kind,
                [round(c, 6) for c in transform.coefficients], constant,
            )
            fallback_reason = (
                f"fitted transform was inverted (kind={transform.kind}, "
                f"coefficients={[round(c, 6) for c in transform.coefficients]}); "
                f"replaced with the constant {constant:.4f} m from this tile's anchors"
            )
            transform = FittedTransform(
                kind=f"{transform.kind}+constant_fallback",
                coefficients=(0.0, constant),
                n_anchors_used=transform.n_anchors_used,
                n_anchors_given=transform.n_anchors_given,
                diagnostics={**transform.diagnostics, "inverted_fit_rejected": True},
            )

        return GCPCalibration(
            height_map=transform.apply(relative_depth),
            transform=transform,
            anchors=anchors,
            stem=stem,
            fallback_reason=fallback_reason,
        )

    def _seed_for(self, stem: str) -> int:
        """Derive a stable per-tile anchor seed.

        Deliberately NOT ``hash()``: Python randomises string hashing per
        process, so the previous implementation drew different anchors on every
        run even with an identical configuration. That silently contradicted
        this class's own reproducibility guarantee -- two identical commands
        produced different numbers, and a recorded ``seed`` could not be
        reproduced from the config alone. CRC32 is stable across processes and
        machines.

        Args:
            stem: Tile identifier.

        Returns:
            A deterministic non-negative seed.
        """
        payload = f"{self.seed}:{stem}".encode()
        return zlib.crc32(payload) & 0x7FFFFFFF

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the configuration."""
        return {
            "tier": "C",
            "path": "gcp",
            "n_anchors": self.n_anchors,
            "strategy": self.strategy,
            "fitter": self.fitter_name,
            "seed": self.seed,
        }
