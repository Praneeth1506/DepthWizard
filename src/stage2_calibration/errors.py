"""Exceptions for Stage 2 calibration."""

from __future__ import annotations

__all__ = ["CalibrationError", "InsufficientAnchorsError", "NotGeoreferencedError"]


class CalibrationError(Exception):
    """Base class for expected Stage 2 failures.

    Args:
        message: What went wrong.
        remedy: Optional concrete next step.
    """

    def __init__(self, message: str, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy

    def __str__(self) -> str:
        """Return the message, with the remedy on a second line if present."""
        return f"{self.message}\n  -> {self.remedy}" if self.remedy else self.message


class InsufficientAnchorsError(CalibrationError):
    """Too few usable anchor points to fit the requested transform."""


class NotGeoreferencedError(CalibrationError):
    """An absolute-height path was asked for on imagery with no CRS.

    Raised by the SRTM path. It exists as its own class because this is a
    hard boundary of the problem, not a recoverable error: without
    georeferencing there is no way to find the overlapping DEM tile.
    """
