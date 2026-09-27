"""Logging setup shared by the CLI and the library.

Stage 1 logs progress to **stdout** (not stderr) so that piping the CLI into a
file captures the run narrative, and so that per-file progress is visible while
a long batch is still running rather than only in a final summary.
"""

from __future__ import annotations

import logging
import sys

__all__ = ["configure_logging", "get_logger", "format_duration"]

_LOG_FORMAT = "%(asctime)s [%(levelname)-7s] %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_ROOT_LOGGER_NAME = "stage1_depth"


def configure_logging(level: str = "INFO") -> None:
    """Install a stdout handler on the Stage 1 logger namespace.

    Idempotent: calling it twice replaces the handler rather than doubling
    every log line, which matters because the CLI configures logging once and
    tests may configure it again per-test.

    Args:
        level: Logging level name, e.g. ``"DEBUG"``, ``"INFO"``, ``"WARNING"``.

    Raises:
        ValueError: If ``level`` is not a recognised logging level name.
    """
    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unknown log level: {level!r}")

    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = False
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setLevel(numeric_level)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a logger inside the Stage 1 namespace.

    Args:
        name: Usually ``__name__``. A leading ``src.`` or package prefix is
            stripped so log lines read ``stage1_depth.tiling`` rather than
            ``src.stage1_depth.tiling``.

    Returns:
        A :class:`logging.Logger` beneath the configured Stage 1 root logger.
    """
    short = name.split(".")[-1]
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{short}")


def format_duration(seconds: float) -> str:
    """Format a duration for human-readable log lines.

    Args:
        seconds: Elapsed wall-clock time.

    Returns:
        ``"842ms"`` under a second, ``"12.4s"`` under a minute, ``"3m 04s"``
        beyond that.
    """
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60.0)
    return f"{int(minutes)}m {rem:04.1f}s"
