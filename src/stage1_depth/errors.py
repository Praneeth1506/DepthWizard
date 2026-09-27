"""Exception hierarchy for Stage 1.

Every failure mode that a user can plausibly hit — a corrupt file, an image
too large for available memory, a bad config value, a model that will not
load — is represented here so that :mod:`run_stage1` can print a short,
actionable message instead of a raw traceback. Anything *not* derived from
:class:`Stage1Error` is a genuine bug and is allowed to surface as a
traceback.
"""

from __future__ import annotations

__all__ = [
    "Stage1Error",
    "ConfigError",
    "InputError",
    "UnreadableImageError",
    "UnsupportedImageError",
    "ImageTooLargeError",
    "ModelLoadError",
    "InferenceError",
    "OutputError",
]


class Stage1Error(Exception):
    """Base class for all expected (i.e. user-facing) Stage 1 failures.

    Args:
        message: What went wrong, in plain language.
        remedy: Optional concrete next step the user can take. Rendered by the
            CLI on its own line so the message stays scannable.
    """

    def __init__(self, message: str, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy

    def __str__(self) -> str:
        """Return the message, with the remedy appended on a second line."""
        if self.remedy:
            return f"{self.message}\n  -> {self.remedy}"
        return self.message


class ConfigError(Stage1Error):
    """A config file or CLI argument is missing, malformed, or out of range."""


class InputError(Stage1Error):
    """The requested input path does not exist or contains nothing usable."""


class UnreadableImageError(Stage1Error):
    """A file exists but could not be decoded (corrupt, truncated, or not an image)."""


class UnsupportedImageError(Stage1Error):
    """A file decoded, but its band/dtype layout cannot be interpreted as RGB."""


class ImageTooLargeError(Stage1Error):
    """The image would exhaust available memory even with tiling enabled.

    Raised *before* allocation is attempted, so the process fails with a clear
    explanation rather than being killed by the OS out-of-memory reaper.
    """


class ModelLoadError(Stage1Error):
    """The Depth Anything V2 checkpoint could not be fetched or instantiated."""


class InferenceError(Stage1Error):
    """A forward pass failed (commonly device out-of-memory on a single tile)."""


class OutputError(Stage1Error):
    """An output artifact could not be written."""
