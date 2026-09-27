"""Trivial baselines every real method must beat.

A plausible-looking RMSE on its own says nothing. Height over an urban tile is
mostly near ground level, so predicting a single constant everywhere already
scores respectably. Unless a method beats that, it has not demonstrably learned
anything -- and that is a very easy result to mistake for success.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .masking import MaskRule, apply_mask
from .predictions import Prediction

if TYPE_CHECKING:  # pragma: no cover
    from .dataset import GamusGroundTruth

__all__ = ["ConstantPredictor"]


@dataclass(frozen=True)
class ConstantPredictor:
    """Predicts one fixed height for every pixel.

    Attributes:
        value: The constant height in metres.
        name: Label recorded as the producer in results.
        fitted_on: Description of the tiles the constant was computed from.
            This matters: a constant fitted on the split being scored is an
            *oracle* baseline and flatters itself, so the two cases must be
            distinguishable in the results.
    """

    value: float
    name: str = "constant-baseline"
    fitted_on: str = "unspecified"

    @classmethod
    def from_tiles(
        cls,
        ground_truth: GamusGroundTruth,
        stems: Sequence[str],
        rule: MaskRule | None = None,
        name: str = "constant-baseline",
    ) -> ConstantPredictor:
        """Fit the constant as the masked mean height over some tiles.

        Fit this on the **train** split, not on the split being scored. The
        masking rule must match the one used for scoring, otherwise the
        constant is the mean of a different pixel population.

        Args:
            ground_truth: Ground-truth source.
            stems: Tiles to average over.
            rule: Masking rule; defaults to :class:`MaskRule`.
            name: Producer label.

        Returns:
            A fitted predictor. With no valid pixels anywhere the constant is
            0.0, which is still a legitimate (if useless) baseline.
        """
        rule = rule or MaskRule()
        total = 0.0
        count = 0
        used = 0
        for stem in stems:
            tile = ground_truth.load(stem)
            outcome = apply_mask(tile.ndsm, tile.labels, rule)
            if outcome.excluded or outcome.n_valid == 0:
                continue
            values = tile.ndsm[outcome.valid].astype(np.float64)
            total += float(values.sum())
            count += int(values.size)
            used += 1
        value = total / count if count else 0.0
        return cls(
            value=float(value),
            name=name,
            fitted_on=f"{used} tile(s), {count} masked pixels",
        )

    def predict(self, stem: str, shape: tuple[int, int]) -> Prediction:
        """Return the constant prediction for one tile.

        Args:
            stem: Tile identifier.
            shape: ``(height, width)`` to fill.

        Returns:
            A :class:`Prediction` in metres.
        """
        return Prediction(
            values=np.full(shape, self.value, dtype=np.float32),
            units="metres",
            stem=stem,
            producer=f"{self.name} (value={self.value:.4f} m, fitted on {self.fitted_on})",
        )
