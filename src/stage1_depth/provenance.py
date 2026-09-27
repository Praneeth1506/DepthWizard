"""Provenance capture: which code, which weights, which library versions.

A Stage 1 run is only reproducible if three separate identities are recorded
*and kept distinguishable*:

1. **The code** that produced the run — this repository's git commit.
2. **The weights** — the Hugging Face repo id *and* the revision SHA resolved
   for it. A model id alone is not enough: a HF repo is mutable, so
   ``Depth-Anything-V2-Large-hf`` can mean different weights on different days.
3. **The environment** — the installed versions of torch, torchvision,
   transformers and the geospatial stack.

These are deliberately reported under separate, explicitly named keys
(``code.git_commit`` versus ``model.huggingface_revision_sha``) because a
sidecar carrying one unlabelled "commit hash" is worse than carrying none: a
reader months later cannot tell which of the two it refers to, and a validation
writeup that cites the wrong one is quietly wrong.

Nothing here raises. Provenance that cannot be determined is reported as
``None`` alongside a machine-readable reason, so its absence is visible rather
than silently omitted.
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from pathlib import Path
from typing import Any

from .logging_utils import get_logger

__all__ = ["git_provenance", "environment_provenance", "REPO_ROOT"]

logger = get_logger(__name__)

#: Repository root inferred from this file's location
#: (``<root>/src/stage1_depth/provenance.py``). Deliberately *not* the current
#: working directory: the commit that matters is the one the running code came
#: from, not whichever directory the user happened to invoke the CLI in.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: Distributions whose versions are recorded for every run.
_TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "numpy",
    "rasterio",
    "Pillow",
    "PyYAML",
)

_GIT_TIMEOUT_SECONDS = 5


def _git(*args: str) -> str | None:
    """Run a git command in the repository root and return its stdout.

    Args:
        *args: Arguments after ``git``, e.g. ``("rev-parse", "HEAD")``.

    Returns:
        Stripped stdout, or ``None`` if git is unavailable, the directory is
        not a repository, or the command failed or timed out.
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_provenance() -> dict[str, Any]:
    """Describe the checkout of *this project* that is producing the run.

    ``git_is_dirty`` matters as much as the commit itself: a run made from a
    working tree with uncommitted edits cannot be reproduced from the commit
    alone, and a validation number derived from such a run should be treated
    with suspicion.

    Returns:
        A mapping with ``git_commit`` (full 40-character SHA of this
        repository's ``HEAD``, or ``None``), ``git_commit_short``,
        ``git_branch``, ``git_is_dirty``, ``git_describe``, ``repo_root``, and
        ``status`` — one of ``"ok"``, ``"not_a_git_repository"`` or
        ``"git_unavailable"`` — explaining any ``None`` above.
    """
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        # Distinguish "git is not installed" from "this is not a checkout",
        # because the remedies differ.
        status = "git_unavailable" if _git("--version") is None else "not_a_git_repository"
        logger.debug("Git provenance unavailable for %s (%s).", REPO_ROOT, status)
        return {
            "git_commit": None,
            "git_commit_short": None,
            "git_branch": None,
            "git_is_dirty": None,
            "git_describe": None,
            "repo_root": str(REPO_ROOT),
            "status": status,
        }

    porcelain = _git("status", "--porcelain")
    return {
        "git_commit": commit,
        "git_commit_short": commit[:12],
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_is_dirty": bool(porcelain) if porcelain is not None else None,
        "git_describe": _git("describe", "--tags", "--always", "--dirty"),
        "repo_root": str(REPO_ROOT),
        "status": "ok",
    }


def environment_provenance() -> dict[str, Any]:
    """Record the interpreter and the installed versions of key dependencies.

    Versions are read from installed distribution metadata rather than by
    importing each package, so this stays cheap and does not drag torch into
    processes that do not need it.

    Returns:
        A mapping of ``python_version``, ``python_implementation``,
        ``platform``, ``machine``, and one ``<name>_version`` entry per tracked
        distribution (``None`` if it is not installed).
    """
    versions: dict[str, Any] = {}
    for package in _TRACKED_PACKAGES:
        key = f"{package.lower()}_version"
        try:
            versions[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        **versions,
    }
