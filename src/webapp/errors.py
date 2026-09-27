"""User-facing errors for the web layer.

Everything a judge can trigger from the browser has to arrive as a sentence
they can act on. The pipeline already raises typed errors with good messages
(:class:`stage1_depth.errors.Stage1Error` and friends); this module carries
them out to HTTP without flattening them into "500 Internal Server Error".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["WebAppError", "UploadError", "UnsupportedInputError", "JobNotFoundError",
           "path_redactor", "redact_payload"]


def path_redactor(*roots: Path | str) -> Callable[[str], str]:
    """Build a function that shortens server paths to bare filenames.

    Error text is projected on a screen during a demo, and a message reading
    "/Users/someone/Desktop/DepthWizard/demo_data/uploads/18a5a3874057/scene.png
    could not be decoded" says nothing the filename alone does not. Only the
    directories this server owns are collapsed -- matching on known roots
    rather than on anything that looks like a path, because "PNG/JPEG" and
    "RMSE/MAE" are not paths and must survive untouched.

    Args:
        *roots: Directories whose paths should be reduced to a basename. Both
            the given spelling and its resolved form are matched, since a
            relative ``--work-dir`` reaches error messages relative.

    Returns:
        A function mapping text to redacted text.
    """
    forms: set[str] = set()
    for root in roots:
        candidate = Path(root)
        for form in (str(candidate), str(candidate.resolve())):
            cleaned = form.rstrip("/")
            # "." and ".." name no directory usefully and would match stray
            # punctuation in otherwise clean prose.
            if cleaned and cleaned not in {".", ".."}:
                forms.add(cleaned)
    # Longest first: the repo root is a prefix of the work dir under it, and
    # the more specific match has to win.
    patterns = [
        re.compile(re.escape(form) + r"(?:/[^\s'\"<>,;:)\]]+)*")
        for form in sorted(forms, key=len, reverse=True)
    ]

    def redact(text: str) -> str:
        """Replace known server paths in ``text`` with their final segment."""
        for pattern in patterns:
            text = pattern.sub(lambda m: m.group(0).rstrip("/").rsplit("/", 1)[-1], text)
        return text

    return redact


def redact_payload(payload: dict[str, Any] | None,
                   redact: Callable[[str], str]) -> dict[str, Any] | None:
    """Apply a redactor to every string in an error payload.

    Args:
        payload: An error body (``error``/``remedy``/``detail``/``traceback``).
        redact: The redactor from :func:`path_redactor`.

    Returns:
        The payload with its strings redacted, or ``None`` if there was none.
    """
    if payload is None:
        return None
    return {k: redact(v) if isinstance(v, str) else v for k, v in payload.items()}


class WebAppError(Exception):
    """A failure the user should see explained, not as a stack trace.

    Args:
        message: What went wrong, in plain language.
        remedy: What the user can do about it.
        status_code: HTTP status to return.
    """

    def __init__(self, message: str, remedy: str | None = None,
                 status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy
        self.status_code = status_code

    def __str__(self) -> str:
        """Return the message, with the remedy on a second line if present."""
        return f"{self.message}\n  -> {self.remedy}" if self.remedy else self.message

    def to_dict(self) -> dict[str, object]:
        """Return the JSON body sent to the browser."""
        return {"error": self.message, "remedy": self.remedy}


class UploadError(WebAppError):
    """The uploaded file is missing, empty, too large, or unreadable."""


class UnsupportedInputError(WebAppError):
    """The file is not one of the formats the problem statement names."""


class JobNotFoundError(WebAppError):
    """A job id was requested that this server does not know about."""

    def __init__(self, job_id: str) -> None:
        """Build the message for an unknown job id."""
        super().__init__(
            f"No job called {job_id!r} on this server.",
            "It may have finished on a previous run — uploads are not kept "
            "across restarts. Upload the image again.",
            status_code=404,
        )
