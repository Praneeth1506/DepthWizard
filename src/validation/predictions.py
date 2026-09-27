"""Loading predictions, and refusing to score the ones that are not in metres.

The single most dangerous thing this harness could do is score a Stage 1
relative depth map against a metric nDSM. The arrays are the same shape and the
arithmetic succeeds, so the result looks exactly like an RMSE -- and means
nothing, because relative depth is defined only up to an arbitrary per-image
scale and shift.

So units are mandatory and explicit. A prediction is scored only when it is
declared to be in metres, and a Stage 1 sidecar is actively inspected: if it
carries Stage 1's "NOT metric" convention string, the prediction is rejected
even if the caller claimed otherwise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .errors import UnitsError, ValidationError

__all__ = ["Prediction", "Units", "load_prediction"]

Units = Literal["metres", "relative"]

#: Substrings that mark a sidecar as describing unitless relative depth. Stage 1
#: writes the first of these into every sidecar it produces.
_RELATIVE_MARKERS: tuple[str, ...] = ("NOT metric", "relative_inverse_depth", "unitless")


@dataclass(frozen=True)
class Prediction:
    """A predicted height map plus what produced it.

    Attributes:
        values: Predicted heights, shape ``(H, W)``.
        units: ``"metres"`` or ``"relative"``. Only metres can be scored.
        stem: Tile identifier this prediction is for.
        source_path: Where it was loaded from, if any.
        producer: Free-text name of the method, e.g. ``"rdah-net ckptA"``.
        stage1_config: The Stage 1 config that produced the depth input, when
            recoverable. Recorded because tile size demonstrably changes Stage 1
            output values, which makes it a hyperparameter affecting accuracy --
            two runs made with different tile sizes are not comparable, and
            without this the difference would be invisible.
        sidecar: The full Stage 1 sidecar, if one was found.
    """

    values: np.ndarray
    units: Units
    stem: str
    source_path: Path | None = None
    producer: str | None = None
    stage1_config: dict[str, Any] | None = None
    sidecar: dict[str, Any] | None = None

    def require_metres(self) -> None:
        """Raise unless this prediction is in metres.

        Raises:
            UnitsError: If the prediction is relative/unitless.
        """
        if self.units != "metres":
            raise UnitsError(
                f"Prediction for {self.stem} is in '{self.units}' units and "
                "cannot be scored against a metric nDSM. Relative depth is "
                "defined only up to an arbitrary scale and shift, so an RMSE "
                "against metres would be a meaningless number.",
                "Run a Stage 2 calibration step to convert it to metres first, "
                "then score the calibrated output. If you only want to check "
                "structural agreement, use a rank/shape comparison instead of "
                "this harness.",
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description (without the pixels)."""
        return {
            "stem": self.stem,
            "units": self.units,
            "source_path": str(self.source_path) if self.source_path else None,
            "producer": self.producer,
            "stage1_config": self.stage1_config,
        }


def _sidecar_for(path: Path) -> tuple[dict[str, Any] | None, Path | None]:
    """Find and parse a Stage 1 sidecar sitting beside a prediction array.

    Args:
        path: Path to the prediction ``.npy``.

    Returns:
        ``(parsed sidecar or None, sidecar path or None)``.
    """
    stem = path.name
    for suffix in ("_depth.npy", ".npy"):
        if stem.endswith(suffix):
            base = stem[: -len(suffix)]
            break
    else:  # pragma: no cover - defensive
        base = path.stem
    candidate = path.parent / f"{base}_stage1.json"
    if candidate.is_file():
        try:
            return json.loads(candidate.read_text(encoding="utf-8")), candidate
        except json.JSONDecodeError:
            return None, candidate
    return None, None


def load_prediction(
    path: str | Path,
    units: Units,
    stem: str | None = None,
    producer: str | None = None,
) -> Prediction:
    """Load a predicted height map from ``.npy``, enforcing declared units.

    Args:
        path: Path to a ``.npy`` array of predicted heights.
        units: What the caller claims the values are. Must be stated; there is
            no default, because guessing is the failure mode this prevents.
        stem: Tile identifier. Inferred from the filename when omitted.
        producer: Free-text description of the method that produced it.

    Returns:
        The loaded :class:`Prediction`.

    Raises:
        ValidationError: If the file is missing or not a 2-D array.
        UnitsError: If the caller declared metres but an accompanying Stage 1
            sidecar says the values are unitless relative depth.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValidationError(f"Prediction file not found: {source}")

    values = np.load(source)
    if values.ndim != 2:
        raise ValidationError(
            f"{source.name}: expected a 2-D height map, got shape {values.shape}."
        )

    sidecar, _ = _sidecar_for(source)
    inferred_stem = stem
    if inferred_stem is None:
        name = source.name
        for suffix in ("_depth.npy", "_pred.npy", ".npy"):
            if name.endswith(suffix):
                inferred_stem = name[: -len(suffix)]
                break

    stage1_config = None
    if sidecar:
        stage1_config = sidecar.get("config")
        blob = json.dumps(sidecar)
        if units == "metres" and any(marker in blob for marker in _RELATIVE_MARKERS):
            raise UnitsError(
                f"{source.name} was declared as metres, but its Stage 1 sidecar "
                "describes the values as unitless relative depth. Refusing to "
                "score it: this is exactly the mistake that produces a "
                "plausible-looking RMSE with no meaning.",
                "Calibrate the depth map to metres (Stage 2) and score the "
                "calibrated result, or pass units='relative' to acknowledge "
                "that it cannot be scored here.",
            )

    return Prediction(
        values=values.astype(np.float32, copy=False),
        units=units,
        stem=inferred_stem or source.stem,
        source_path=source,
        producer=producer,
        stage1_config=stage1_config,
        sidecar=sidecar,
    )
