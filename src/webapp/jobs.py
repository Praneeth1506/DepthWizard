"""Job state for uploads being processed.

Processing is deliberately serialised through one worker thread. Stage 1 Large
holds a GPU-resident model and running two of them concurrently on a laptop is
a reliable way to exhaust memory mid-demo — so a second upload queues rather
than competing, and the UI is told where it sits in the queue.

Jobs live in memory only. That is a deliberate scope limit for this session:
persistence belongs with deployment packaging, which is explicitly not in
scope.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

__all__ = ["JobState", "JobStep", "Job", "JobStore"]


class JobState(str, Enum):
    """Where a job is in its lifecycle."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStep(str, Enum):
    """Which pipeline stage a running job is in.

    Surfaced to the UI so a long Stage 1 pass reads as progress rather than a
    frozen page.
    """

    RECEIVED = "received"
    INSPECTING = "inspecting"
    STAGE1 = "stage1_depth"
    STAGE2 = "stage2_calibration"
    EXPORT = "scene_export"
    VALIDATION = "validation"
    COMPLETE = "complete"


#: Human wording for each step, shown verbatim in the progress panel.
STEP_LABELS: dict[str, str] = {
    JobStep.RECEIVED: "Upload received",
    JobStep.INSPECTING: "Inspecting image and checking georeferencing",
    JobStep.STAGE1: "Stage 1 — extracting relative depth (Depth Anything V2)",
    JobStep.STAGE2: "Stage 2 — calibrating to absolute height",
    JobStep.EXPORT: "Preparing 3D scene",
    JobStep.VALIDATION: "Comparing against reference heights",
    JobStep.COMPLETE: "Complete",
}


@dataclass
class Job:
    """One uploaded image being turned into a navigable scene.

    Attributes:
        id: Opaque job identifier, also the scene directory name.
        filename: Original upload filename, echoed back in the UI.
        state: Lifecycle state.
        step: Current pipeline step.
        progress: Fraction complete in ``[0, 1]``, for the progress bar.
        message: Current human-readable status line.
        error: Error payload when the job failed.
        result: Result payload when the job succeeded.
        created_utc: When the upload arrived.
        timings: Per-step wall-clock seconds, reported to the user.
        cancelled: Set when the client abandoned the job.
    """

    id: str
    filename: str
    state: JobState = JobState.QUEUED
    step: JobStep = JobStep.RECEIVED
    progress: float = 0.0
    message: str = "Queued"
    error: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat())
    timings: dict[str, float] = field(default_factory=dict)
    cancelled: bool = False
    workdir: Path | None = None

    def to_dict(self, queue_position: int | None = None) -> dict[str, Any]:
        """Return the JSON the browser polls for.

        Args:
            queue_position: Jobs ahead of this one, when queued.

        Returns:
            A JSON-serialisable status document.
        """
        return {
            "id": self.id,
            "filename": self.filename,
            "state": self.state.value,
            "step": self.step.value,
            "step_label": STEP_LABELS.get(self.step, self.step.value),
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "result": self.result,
            "created_utc": self.created_utc,
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
            "queue_position": queue_position,
        }


class JobStore:
    """Thread-safe registry of jobs, newest first."""

    def __init__(self, limit: int = 50) -> None:
        """Create an empty store.

        Args:
            limit: Most jobs to retain before dropping the oldest finished one.
        """
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._limit = limit

    def create(self, filename: str) -> Job:
        """Register a new queued job.

        Args:
            filename: Original upload filename.

        Returns:
            The created job.
        """
        job = Job(id=uuid.uuid4().hex[:12], filename=filename)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._evict_locked()
        return job

    def _evict_locked(self) -> None:
        """Drop the oldest finished jobs once the store is over its limit."""
        while len(self._order) > self._limit:
            for index, job_id in enumerate(self._order):
                if self._jobs[job_id].state in (
                        JobState.DONE, JobState.FAILED, JobState.CANCELLED):
                    self._order.pop(index)
                    self._jobs.pop(job_id, None)
                    break
            else:
                break

    def get(self, job_id: str) -> Job | None:
        """Return a job by id, or ``None``."""
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> None:
        """Mutate a job's fields atomically.

        Args:
            job_id: Job to update.
            **fields: Attributes to set.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in fields.items():
                setattr(job, key, value)

    def recent(self, limit: int = 20) -> list[Job]:
        """Return the most recent jobs, newest first."""
        with self._lock:
            return [self._jobs[i] for i in reversed(self._order[-limit:])]

    def queue_position(self, job_id: str) -> int | None:
        """How many queued/running jobs sit ahead of this one.

        Args:
            job_id: Job to locate.

        Returns:
            Zero when it is next (or running), or ``None`` if not waiting.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != JobState.QUEUED:
                return None
            ahead = 0
            for other_id in self._order:
                if other_id == job_id:
                    break
                other = self._jobs[other_id]
                if other.state in (JobState.QUEUED, JobState.RUNNING):
                    ahead += 1
            return ahead
