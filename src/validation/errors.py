"""Exceptions for the validation harness.

Separate from Stage 1's hierarchy because the harness is a distinct
deliverable: it scores *any* method's predictions, including ones Stage 1 had
no part in producing.
"""

from __future__ import annotations

__all__ = [
    "ValidationError",
    "UnitsError",
    "TileNotFoundError",
    "InsufficientDataError",
    "SplitError",
]


class ValidationError(Exception):
    """Base class for expected validation failures.

    Args:
        message: What went wrong.
        remedy: Optional concrete next step, rendered on its own line.
    """

    def __init__(self, message: str, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy

    def __str__(self) -> str:
        """Return the message, with the remedy on a second line if present."""
        return f"{self.message}\n  -> {self.remedy}" if self.remedy else self.message


class UnitsError(ValidationError):
    """A prediction was offered for metric scoring without being in metres.

    This is its own class because it is the single most dangerous mistake the
    harness can prevent: relative depth scored against a metric nDSM produces a
    number that looks like an RMSE, is reported like an RMSE, and means
    nothing.
    """


class TileNotFoundError(ValidationError):
    """A referenced GAMUS tile has no converted ground truth on disk."""


class InsufficientDataError(ValidationError):
    """Masking left too few valid pixels for a metric to be meaningful."""


class SplitError(ValidationError):
    """The frozen evaluation split file is missing, malformed, or inconsistent."""
