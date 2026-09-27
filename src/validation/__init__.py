"""Validation harness: score predicted height maps against GAMUS ground truth.

A deliverable in its own right, separate from Stage 2. Without it we cannot
tell a domain gap from an input-convention bug, cannot tell whether fine-tuning
helped, and cannot tell whether a training-free approach is good enough to
ship.

Typical use::

    from validation import GamusGroundTruth, ConstantPredictor, evaluate, load_splits

    truth = GamusGroundTruth("sample_data")
    splits = load_splits("configs/eval_splits.json")
    baseline = ConstantPredictor.from_tiles(truth, splits.stems("train"))
    report = evaluate(baseline.predict, truth, splits.stems("val"))
    print(report.summary())
"""

from __future__ import annotations

__version__ = "0.1.0"

from .baselines import ConstantPredictor
from .dataset import GAMUS_CLASS_NAMES, GamusGroundTruth, GroundTruthTile
from .errors import (
    InsufficientDataError,
    SplitError,
    TileNotFoundError,
    UnitsError,
    ValidationError,
)
from .harness import EvaluationReport, TileResult, evaluate
from .masking import MaskOutcome, MaskRule, apply_mask
from .metrics import MetricAccumulator, MetricResult, compute_metrics
from .predictions import Prediction, load_prediction
from .splits import EvalSplits, build_splits, load_splits

__all__ = [
    "__version__",
    "ConstantPredictor",
    "GamusGroundTruth",
    "GroundTruthTile",
    "GAMUS_CLASS_NAMES",
    "ValidationError",
    "UnitsError",
    "TileNotFoundError",
    "InsufficientDataError",
    "SplitError",
    "evaluate",
    "EvaluationReport",
    "TileResult",
    "MaskRule",
    "MaskOutcome",
    "apply_mask",
    "MetricAccumulator",
    "MetricResult",
    "compute_metrics",
    "Prediction",
    "load_prediction",
    "EvalSplits",
    "build_splits",
    "load_splits",
]
