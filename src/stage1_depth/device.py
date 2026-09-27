"""Compute-device selection and reporting.

Stage 1 never hardcodes a device. :func:`select_device` resolves the config's
request (``auto`` by default) against what the host actually has, and returns a
:class:`DeviceInfo` that carries a human-readable name for the log line and for
the metadata sidecar — reproducibility notes that say only "cuda" are much less
useful six weeks later than ones that say "NVIDIA GeForce RTX 4080".
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import torch

from .logging_utils import get_logger

__all__ = ["DeviceInfo", "select_device", "available_memory_bytes"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    """Where inference will run, and what to call it in logs and metadata.

    Attributes:
        kind: ``"cuda"``, ``"mps"``, or ``"cpu"``.
        name: Marketing/model name of the accelerator, or the CPU description.
        torch_device: The :class:`torch.device` to move tensors and models to.
        half_precision: Whether float16 inference is actually in effect. This
            can be ``False`` even when the config asked for it, because half
            precision is only honoured on CUDA.
        total_memory_bytes: Device VRAM where the backend reports it, else
            ``None`` (CPU and MPS share host RAM).
    """

    kind: str
    name: str
    torch_device: torch.device
    half_precision: bool
    total_memory_bytes: int | None = None

    @property
    def dtype(self) -> torch.dtype:
        """Tensor dtype to run the model in."""
        return torch.float16 if self.half_precision else torch.float32

    def describe(self) -> str:
        """Return a one-line summary suitable for a log statement."""
        parts = [f"{self.kind} ({self.name})"]
        if self.total_memory_bytes:
            parts.append(f"{self.total_memory_bytes / 1024**3:.1f} GiB VRAM")
        parts.append("float16" if self.half_precision else "float32")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary for the metadata sidecar."""
        return {
            "kind": self.kind,
            "name": self.name,
            "half_precision": self.half_precision,
            "total_memory_bytes": self.total_memory_bytes,
        }


def _cpu_name() -> str:
    """Best-effort human-readable CPU description."""
    machine = platform.machine() or "unknown-arch"
    processor = platform.processor() or ""
    if processor and processor != machine:
        return f"{processor} ({machine})"
    return machine


def select_device(requested: str = "auto", allow_mps: bool = True,
                  half_precision: bool = False) -> DeviceInfo:
    """Resolve a device request against the hardware actually present.

    ``auto`` prefers CUDA, then Apple Metal (MPS) if ``allow_mps``, then CPU.
    An explicit request for an unavailable backend degrades to CPU with a
    warning rather than raising: a batch that runs slowly is more useful to a
    judge than one that refuses to start.

    Args:
        requested: ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
        allow_mps: Whether ``auto`` may select Apple Metal.
        half_precision: Whether float16 was requested. Only honoured on CUDA.

    Returns:
        The resolved :class:`DeviceInfo`. The caller is expected to log
        :meth:`DeviceInfo.describe`.
    """
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

    if requested == "auto":
        kind = "cuda" if cuda_ok else ("mps" if (mps_ok and allow_mps) else "cpu")
    else:
        kind = requested
        if kind == "cuda" and not cuda_ok:
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            kind = "cpu"
        elif kind == "mps" and not mps_ok:
            logger.warning("MPS requested but unavailable; falling back to CPU.")
            kind = "cpu"

    if kind == "cuda":
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        return DeviceInfo(
            kind="cuda",
            name=props.name,
            torch_device=torch.device("cuda", index),
            half_precision=half_precision,
            total_memory_bytes=int(props.total_memory),
        )

    if half_precision:
        logger.warning(
            "half_precision is only honoured on CUDA; running float32 on %s.", kind
        )

    if kind == "mps":
        return DeviceInfo(
            kind="mps",
            name=f"Apple Metal ({platform.machine()})",
            torch_device=torch.device("mps"),
            half_precision=False,
        )

    return DeviceInfo(
        kind="cpu",
        name=_cpu_name(),
        torch_device=torch.device("cpu"),
        half_precision=False,
    )


def available_memory_bytes() -> int | None:
    """Estimate host RAM available for a working set, in bytes.

    Uses ``/proc/meminfo`` on Linux (which reports genuinely *available*
    memory), and falls back to total physical memory via :mod:`os.sysconf` on
    other POSIX hosts including macOS. Returns ``None`` when neither source is
    readable, in which case callers should skip the memory guard rather than
    guessing.

    Returns:
        Bytes available, or ``None`` if undeterminable.
    """
    import os

    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and pages > 0:
            return int(page_size) * int(pages)
    except (OSError, ValueError, AttributeError):
        pass

    return None
