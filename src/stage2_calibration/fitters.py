"""Pluggable relative-depth to absolute-height fits.

Kept behind a small interface so the fitting method can be swapped -- an MLP,
a robust regressor -- without restructuring the calibrator or the evaluation.
Every fitter reports the coefficients it found, because a calibration whose
transform is not recorded cannot be reproduced or sanity-checked.

The deliberate limitation of everything here: these are **global** transforms.
One function maps relative depth to height across a whole tile. That can
represent a scene-wide scale and offset; it cannot represent a building being
discrete and vertical while the ground beside it is flat. Expect that to show
in the per-class numbers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .errors import InsufficientAnchorsError

__all__ = [
    "FittedTransform",
    "Fitter",
    "AffineFitter",
    "RobustAffineFitter",
    "PolynomialFitter",
    "FITTERS",
    "get_fitter",
]


@dataclass(frozen=True)
class FittedTransform:
    """A fitted mapping from relative depth to absolute height.

    Attributes:
        kind: Name of the fitter that produced it.
        coefficients: Polynomial coefficients, highest power first, as
            :func:`numpy.polyval` expects.
        n_anchors_used: Anchors that survived any robust trimming.
        n_anchors_given: Anchors the fitter was handed.
        diagnostics: Fitter-specific extras (residuals, iterations).
    """

    kind: str
    coefficients: tuple[float, ...]
    n_anchors_used: int
    n_anchors_given: int
    diagnostics: dict[str, Any]

    def apply(self, relative_depth: np.ndarray) -> np.ndarray:
        """Map relative depth to absolute height in metres.

        Args:
            relative_depth: Unitless relative depth, any shape.

        Returns:
            Float32 heights in metres, same shape.
        """
        return np.polyval(
            np.asarray(self.coefficients, dtype=np.float64),
            relative_depth.astype(np.float64),
        ).astype(np.float32)

    def is_inverted(self, sample_range: tuple[float, float]) -> bool:
        """Whether the transform decreases height as relative depth increases.

        Stage 1's convention is that larger relative depth means *higher*
        ground, so a transform that reverses that ordering has not merely
        mis-scaled the scene, it has turned it inside out: roofs become pits.
        Checked by evaluating across the observed depth range rather than by
        reading a slope coefficient, so it works for polynomial fits too.

        Args:
            sample_range: ``(min, max)`` of the relative depth the transform
                will be applied to.

        Returns:
            ``True`` if the mapping is net decreasing across that range.
        """
        low, high = float(sample_range[0]), float(sample_range[1])
        if not np.isfinite([low, high]).all() or high <= low:
            return False
        probe = np.linspace(low, high, 32)
        values = self.apply(probe.astype(np.float32))
        return bool(values[-1] < values[0])

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description."""
        return {
            "kind": self.kind,
            "coefficients": list(self.coefficients),
            "n_anchors_used": self.n_anchors_used,
            "n_anchors_given": self.n_anchors_given,
            "diagnostics": self.diagnostics,
        }


class Fitter(Protocol):
    """Interface every fitting method satisfies."""

    name: str
    min_anchors: int

    def fit(self, depth: np.ndarray, height: np.ndarray) -> FittedTransform:
        """Fit a transform from paired anchor samples."""
        ...


def _check(depth: np.ndarray, height: np.ndarray, minimum: int, name: str) -> None:
    """Validate paired anchor arrays.

    Args:
        depth: Relative depth at the anchors.
        height: True height at the anchors.
        minimum: Fewest anchors this fitter can use.
        name: Fitter name, for the message.

    Raises:
        ValueError: If the arrays disagree in shape.
        InsufficientAnchorsError: If there are too few anchors.
    """
    if depth.shape != height.shape:
        raise ValueError(
            f"anchor depth and height must have the same shape, got "
            f"{depth.shape} and {height.shape}."
        )
    if depth.size < minimum:
        raise InsufficientAnchorsError(
            f"{name} needs at least {minimum} anchor points, got {depth.size}.",
            "Increase --anchors, or widen the masking rule if anchors are "
            "being rejected as fill.",
        )


@dataclass(frozen=True)
class AffineFitter:
    """Ordinary least-squares affine fit, ``height = a * depth + b``.

    The natural starting point: relative depth is defined up to a scale and a
    shift, so an affine map is exactly the transform that a perfect
    relative-depth model would need and no more.
    """

    name: str = "affine"
    min_anchors: int = 2

    def fit(self, depth: np.ndarray, height: np.ndarray) -> FittedTransform:
        """Fit scale and offset by least squares.

        Args:
            depth: Relative depth at the anchors.
            height: True height at the anchors, in metres.

        Returns:
            The fitted transform.

        Raises:
            InsufficientAnchorsError: If too few anchors are supplied.
        """
        _check(depth, height, self.min_anchors, self.name)
        x = depth.astype(np.float64).ravel()
        y = height.astype(np.float64).ravel()
        if float(np.var(x)) <= 1e-12:
            # Degenerate: every anchor has the same depth, so scale is
            # unidentifiable. Fall back to a pure offset rather than blowing up.
            return FittedTransform(
                self.name, (0.0, float(np.mean(y))), x.size, x.size,
                {"degenerate": "zero depth variance at anchors; offset only"},
            )
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (slope * x + intercept)
        return FittedTransform(
            self.name, (float(slope), float(intercept)), x.size, x.size,
            {"anchor_rmse": float(np.sqrt(np.mean(residual ** 2)))},
        )


@dataclass(frozen=True)
class RobustAffineFitter:
    """Affine fit with iterative outlier trimming.

    A handful of anchors landing on rooftops or tree crowns can drag a global
    affine fit badly, and with only 5-10 GCPs a single bad point is a large
    share of the evidence. Each round drops anchors whose residual exceeds
    ``sigma`` robust standard deviations and refits.

    Attributes:
        sigma: Residual cutoff in robust standard deviations.
        iterations: Number of trimming rounds.
        keep_fraction: Never trim below this share of the original anchors.
    """

    sigma: float = 2.5
    iterations: int = 3
    keep_fraction: float = 0.5
    name: str = "robust_affine"
    min_anchors: int = 4

    def fit(self, depth: np.ndarray, height: np.ndarray) -> FittedTransform:
        """Fit by repeated least squares with outlier rejection.

        Args:
            depth: Relative depth at the anchors.
            height: True height at the anchors, in metres.

        Returns:
            The fitted transform.

        Raises:
            InsufficientAnchorsError: If too few anchors are supplied.
        """
        _check(depth, height, self.min_anchors, self.name)
        x = depth.astype(np.float64).ravel()
        y = height.astype(np.float64).ravel()
        keep = np.ones(x.size, dtype=bool)
        floor = max(self.min_anchors, int(self.keep_fraction * x.size))
        trimmed = []

        for _ in range(self.iterations):
            if keep.sum() < self.min_anchors or float(np.var(x[keep])) <= 1e-12:
                break
            slope, intercept = np.polyfit(x[keep], y[keep], 1)
            residual = np.abs(y - (slope * x + intercept))
            # Median absolute deviation: a mean/std cutoff would itself be
            # dragged by the outliers it is meant to find.
            mad = float(np.median(np.abs(residual[keep] - np.median(residual[keep]))))
            scale = 1.4826 * mad
            if scale <= 1e-9:
                break
            candidate = residual <= (np.median(residual[keep]) + self.sigma * scale)
            if candidate.sum() < floor:
                break
            if np.array_equal(candidate, keep):
                break
            keep = candidate
            trimmed.append(int(x.size - keep.sum()))

        if keep.sum() < self.min_anchors or float(np.var(x[keep])) <= 1e-12:
            return AffineFitter().fit(depth, height)

        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        residual = y[keep] - (slope * x[keep] + intercept)
        return FittedTransform(
            self.name, (float(slope), float(intercept)), int(keep.sum()), x.size,
            {
                "anchor_rmse": float(np.sqrt(np.mean(residual ** 2))),
                "trimmed_per_round": trimmed,
            },
        )


@dataclass(frozen=True)
class PolynomialFitter:
    """Least-squares polynomial fit of configurable degree.

    Included to test whether the relative-to-absolute relationship is
    non-linear rather than merely mis-scaled. Degree above 2 is rarely
    justified by a handful of GCPs and will happily overfit them.

    Attributes:
        degree: Polynomial degree.
    """

    degree: int = 2
    name: str = "polynomial"

    @property
    def min_anchors(self) -> int:
        """Fewest anchors that can determine the coefficients."""
        return self.degree + 1

    def fit(self, depth: np.ndarray, height: np.ndarray) -> FittedTransform:
        """Fit a polynomial of the configured degree.

        Args:
            depth: Relative depth at the anchors.
            height: True height at the anchors, in metres.

        Returns:
            The fitted transform.

        Raises:
            InsufficientAnchorsError: If too few anchors are supplied.
        """
        _check(depth, height, self.min_anchors, f"{self.name}(degree={self.degree})")
        x = depth.astype(np.float64).ravel()
        y = height.astype(np.float64).ravel()
        if float(np.var(x)) <= 1e-12:
            return FittedTransform(
                f"{self.name}{self.degree}", (0.0, float(np.mean(y))), x.size, x.size,
                {"degenerate": "zero depth variance at anchors; offset only"},
            )
        coefficients = np.polyfit(x, y, self.degree)
        residual = y - np.polyval(coefficients, x)
        return FittedTransform(
            f"{self.name}{self.degree}", tuple(float(c) for c in coefficients),
            x.size, x.size,
            {"anchor_rmse": float(np.sqrt(np.mean(residual ** 2)))},
        )


#: Registry of fitters by name. Add an entry to make a new method available
#: from the CLI without touching the calibrator.
FITTERS: dict[str, Callable[[], Any]] = {
    "affine": AffineFitter,
    "robust_affine": RobustAffineFitter,
    "polynomial2": lambda: PolynomialFitter(degree=2),
    "polynomial3": lambda: PolynomialFitter(degree=3),
}


def get_fitter(name: str) -> Any:
    """Construct a fitter by registry name.

    Args:
        name: Key in :data:`FITTERS`.

    Returns:
        A fitter instance.

    Raises:
        CalibrationError: If the name is unknown.
    """
    from .errors import CalibrationError

    if name not in FITTERS:
        raise CalibrationError(
            f"Unknown fitter {name!r}.",
            f"Available: {', '.join(sorted(FITTERS))}.",
        )
    return FITTERS[name]()
