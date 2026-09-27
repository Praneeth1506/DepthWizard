"""Metric accumulation for height predictions.

The rubric names RMSE, MAE and correlation, so those are what this computes.

Everything goes through :class:`MetricAccumulator`, which stores **moments
rather than pixels**. That matters for two reasons. Pooling a metric over many
tiles must not mean averaging per-tile RMSEs -- that weights a tile with 10,000
valid pixels the same as one with 1,000,000, and gives a number that matches no
definition of RMSE. And keeping every pixel of a 1024x1024 tile across
thousands of tiles simply will not fit in memory. Accumulating sums lets the
pooled RMSE, MAE and Pearson correlation all come out exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["MetricAccumulator", "MetricResult", "compute_metrics"]

#: Below this many valid pixels a correlation is noise, so it is reported as
#: ``None`` rather than as a number that invites over-reading. RMSE and MAE are
#: still meaningful on small samples and are always reported.
MIN_PIXELS_FOR_CORRELATION: int = 100


@dataclass(frozen=True)
class MetricResult:
    """Scores over one set of pixels.

    Attributes:
        n_pixels: Number of valid pixels the metrics were computed over.
        rmse: Root mean squared error, in metres.
        mae: Mean absolute error, in metres.
        correlation: Pearson correlation between prediction and truth, or
            ``None`` when undefined (too few pixels, or either side constant).
        bias: Mean signed error (prediction minus truth), in metres. Not in the
            rubric, but it separates "wrong scale" from "wrong shape", which is
            exactly the distinction that matters while the RDAH-Net input
            convention is unresolved.
        pred_mean: Mean of the predictions.
        truth_mean: Mean of the ground truth.
        truth_std: Standard deviation of the ground truth, i.e. how much
            vertical variation the scene actually contains.

            Reported because it makes an otherwise invisible distinction
            available: for an optimal affine fit,
            ``rmse = truth_std * sqrt(1 - correlation**2)`` exactly. A large
            RMSE over a scene with large ``truth_std`` is a different situation
            from the same RMSE over a flat one, and without this field a reader
            cannot tell them apart. See ``docs/PROJECT_CONTEXT.md`` section 4.4.
        pred_std: Standard deviation of the predictions. A value near zero
            means the method predicted an almost constant surface.
    """

    n_pixels: int
    rmse: float | None
    mae: float | None
    correlation: float | None
    bias: float | None
    pred_mean: float | None
    truth_mean: float | None
    truth_std: float | None = None
    pred_std: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""
        return {
            "n_pixels": self.n_pixels,
            "rmse": self.rmse,
            "mae": self.mae,
            "correlation": self.correlation,
            "bias": self.bias,
            "pred_mean": self.pred_mean,
            "truth_mean": self.truth_mean,
            "truth_std": self.truth_std,
            "pred_std": self.pred_std,
        }


class MetricAccumulator:
    """Accumulate the moments needed for pooled RMSE, MAE and correlation.

    Accumulators are mergeable, so per-tile results roll up into per-class and
    per-city results without re-reading any pixels.

    Example:
        >>> acc = MetricAccumulator()
        >>> acc.update(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        >>> acc.result().rmse
        0.0
    """

    def __init__(self) -> None:
        """Start an empty accumulator."""
        self.n = 0
        self.sum_abs_err = 0.0
        self.sum_sq_err = 0.0
        self.sum_err = 0.0
        self.sum_p = 0.0
        self.sum_g = 0.0
        self.sum_pp = 0.0
        self.sum_gg = 0.0
        self.sum_pg = 0.0

    def update(self, prediction: np.ndarray, truth: np.ndarray) -> None:
        """Add a batch of paired values.

        Args:
            prediction: Predicted heights in metres, any shape.
            truth: Ground-truth heights in metres, same shape.

        Raises:
            ValueError: If the shapes differ.
        """
        if prediction.shape != truth.shape:
            raise ValueError(
                f"prediction and truth must have the same shape, got "
                f"{prediction.shape} and {truth.shape}."
            )
        p = prediction.reshape(-1).astype(np.float64)
        g = truth.reshape(-1).astype(np.float64)
        if p.size == 0:
            return
        err = p - g
        self.n += int(p.size)
        self.sum_abs_err += float(np.abs(err).sum())
        self.sum_sq_err += float((err * err).sum())
        self.sum_err += float(err.sum())
        self.sum_p += float(p.sum())
        self.sum_g += float(g.sum())
        self.sum_pp += float((p * p).sum())
        self.sum_gg += float((g * g).sum())
        self.sum_pg += float((p * g).sum())

    def merge(self, other: MetricAccumulator) -> None:
        """Fold another accumulator into this one.

        Args:
            other: Accumulator to absorb. Left unchanged.
        """
        self.n += other.n
        self.sum_abs_err += other.sum_abs_err
        self.sum_sq_err += other.sum_sq_err
        self.sum_err += other.sum_err
        self.sum_p += other.sum_p
        self.sum_g += other.sum_g
        self.sum_pp += other.sum_pp
        self.sum_gg += other.sum_gg
        self.sum_pg += other.sum_pg

    def result(self) -> MetricResult:
        """Compute the metrics from the accumulated moments.

        Returns:
            A :class:`MetricResult`. With no pixels every field is ``None``;
            correlation is ``None`` when the sample is tiny or either side has
            no variance (a constant predictor, for instance, has none).
        """
        if self.n == 0:
            return MetricResult(0, None, None, None, None, None, None, None, None)

        n = float(self.n)
        rmse = math.sqrt(max(self.sum_sq_err / n, 0.0))
        mae = self.sum_abs_err / n
        bias = self.sum_err / n
        pred_mean = self.sum_p / n
        truth_mean = self.sum_g / n

        # Clamped at zero: accumulated moments can give a tiny negative
        # variance for a constant field through floating-point cancellation.
        var_p = max(self.sum_pp / n - pred_mean * pred_mean, 0.0)
        var_g = max(self.sum_gg / n - truth_mean * truth_mean, 0.0)

        correlation: float | None = None
        if self.n >= MIN_PIXELS_FOR_CORRELATION and var_p > 1e-12 and var_g > 1e-12:
            cov = self.sum_pg / n - pred_mean * truth_mean
            value = cov / math.sqrt(var_p * var_g)
            correlation = float(max(-1.0, min(1.0, value)))

        return MetricResult(
            self.n, rmse, mae, correlation, bias, pred_mean, truth_mean,
            math.sqrt(var_g), math.sqrt(var_p),
        )


def compute_metrics(prediction: np.ndarray, truth: np.ndarray) -> MetricResult:
    """Score one pair of arrays directly.

    Args:
        prediction: Predicted heights in metres.
        truth: Ground-truth heights in metres, same shape.

    Returns:
        The metrics over every element.
    """
    accumulator = MetricAccumulator()
    accumulator.update(prediction, truth)
    return accumulator.result()
