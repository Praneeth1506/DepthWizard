"""FastAPI application for the interactive visualization platform.

Three capabilities the problem statement names, all reachable from the browser:
upload imagery, view the reconstructed terrain, and validate heights against
reference data. The third already existed in the validation harness but was
command-line only; it is wired in here rather than reimplemented, so a figure
shown in the UI is the same figure ``run_validation.py`` would print.

Processing runs on a single worker thread. A second upload queues behind the
first instead of competing for the GPU, and the UI is told its queue position.
"""

from __future__ import annotations

import logging
import queue
import re
import shutil
import tempfile
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from stage1_depth import Stage1Error

from .dsm_export import DsmExportError, safe_scene_dir, scene_geotiff
from .errors import (
    JobNotFoundError,
    UploadError,
    WebAppError,
    path_redactor,
    redact_payload,
)
from .jobs import JobState, JobStep, JobStore
from .runner import ALLOWED_SUFFIXES, ModelCache, PipelineRunner, RunOptions
from .stage_view import StageViewError, build_stage_view


class RevalidatedStaticFiles(StaticFiles):
    """Static files a browser must check with the server before reusing.

    Starlette sends an ``ETag`` and a ``Last-Modified`` but no ``Cache-Control``.
    With no directive at all a browser falls back to *heuristic* freshness --
    roughly a tenth of the file's age -- and during that window it serves its
    copy without asking the server anything. Two things that matter here break
    under that rule:

    * ``scenes/index.json`` gains an entry on every upload, so a cached copy is
      one that has never heard of the scene the user just made;
    * the viewer's own JavaScript, so a fix to it may not reach the browser that
      needs it for hours.

    ``no-cache`` does not disable caching. It requires revalidation: the browser
    still keeps the file and still sends ``If-None-Match``, and an unchanged file
    comes back as an empty ``304``. The cost is one conditional request per file;
    the thing it buys is that what is on screen is what is on disk.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Any:
        """Return the file with revalidation required.

        Args:
            *args: Passed through to Starlette.
            **kwargs: Passed through to Starlette.

        Returns:
            The response, with ``Cache-Control: no-cache`` added.
        """
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


#: Characters kept when reusing an uploaded filename on disk. The saved name is
#: what the pipeline's error messages quote, so it has to resemble what the user
#: actually sent -- "input.png could not be decoded" is baffling when they
#: uploaded "broken.png".
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str, fallback: str) -> str:
    """Return a filesystem-safe version of an uploaded filename.

    Args:
        name: The client-supplied filename.
        fallback: Used when nothing usable survives sanitising.

    Returns:
        A basename with no path separators or surprising characters.
    """
    cleaned = _SAFE_NAME.sub("_", Path(name).name).strip("._")
    return cleaned[:80] or fallback

__all__ = ["create_app"]

logger = logging.getLogger("webapp")

#: Largest upload accepted, before the pipeline's own memory guard applies.
#: A cap here means an oversized file is refused in seconds rather than after a
#: long streaming write.
MAX_UPLOAD_BYTES: int = 512 * 1024 * 1024

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWER_ROOT = REPO_ROOT / "src" / "stage3_render"


def _save_upload(upload: UploadFile, destination: Path) -> int:
    """Stream an upload to disk, enforcing the size cap.

    Args:
        upload: The incoming file.
        destination: Where to write it.

    Returns:
        Bytes written.

    Raises:
        UploadError: If the file exceeds :data:`MAX_UPLOAD_BYTES`.
    """
    total = 0
    with destination.open("wb") as handle:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                handle.close()
                destination.unlink(missing_ok=True)
                raise UploadError(
                    f"“{upload.filename}” is larger than the "
                    f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
                    "Crop or downsample the image and try again. Very large "
                    "scenes are better processed with the command-line tool.",
                    status_code=413,
                )
            handle.write(chunk)
    return total


def create_app(work_root: Path | None = None, dem_source: object = None) -> FastAPI:
    """Build the application.

    Args:
        work_root: Directory for uploads and generated scenes. A temporary
            directory is used when omitted, which is what the tests want.
        dem_source: DEM source for DEM anchoring; ``None`` uses public GLO-30
            tiles. Injected by tests so they never reach the network.

    Returns:
        The configured FastAPI app.
    """
    root = Path(work_root) if work_root else Path(tempfile.mkdtemp(prefix="depthwizard-"))
    scenes_root = root / "scenes"
    uploads_root = root / "uploads"
    for directory in (scenes_root, uploads_root):
        directory.mkdir(parents=True, exist_ok=True)

    # Error text is read off a projector. Server paths are collapsed to bare
    # filenames on the way out: the directory adds nothing the user can act on.
    redact = path_redactor(root, scenes_root, uploads_root, REPO_ROOT)

    app = FastAPI(title="Single-View RGB to 3D Elevation", version="0.1.0")
    store = JobStore()
    models = ModelCache()
    runner = PipelineRunner(models, scenes_root, dem_source)
    work_queue: queue.Queue[str | None] = queue.Queue()
    pending: dict[str, dict[str, Any]] = {}

    def report(job_id: str) -> Callable[[JobStep, float, str], None]:
        """Build a progress callback bound to one job."""
        def _report(step: JobStep, progress: float, message: str) -> None:
            store.update(job_id, step=step, progress=progress, message=message)
        return _report

    def cancel_check(job_id: str) -> Callable[[], bool]:
        """Build a cancellation probe bound to one job.

        Bound explicitly rather than closing over the worker loop's variable:
        the loop reassigns ``job_id`` each iteration, so a late-firing closure
        would read the wrong job.
        """
        def _cancelled() -> bool:
            job = store.get(job_id)
            return bool(job and job.cancelled)
        return _cancelled

    def worker() -> None:
        """Process queued jobs one at a time."""
        while True:
            job_id = work_queue.get()
            if job_id is None:
                return
            job = store.get(job_id)
            payload = pending.pop(job_id, None)
            if job is None or payload is None:
                work_queue.task_done()
                continue
            if job.cancelled:
                store.update(job_id, state=JobState.CANCELLED,
                             message="Cancelled before processing started.")
                work_queue.task_done()
                continue

            store.update(job_id, state=JobState.RUNNING, progress=0.02,
                         message="Starting")
            try:
                result = runner.run(
                    job_id, payload["image"], payload["workdir"],
                    payload["options"], payload["reference"],
                    report(job_id), cancel_check(job_id),
                )
                store.update(job_id, state=JobState.DONE, step=JobStep.COMPLETE,
                             progress=1.0, message="Complete", result=result,
                             timings=result.get("timings", {}))
            except (WebAppError, Stage1Error) as exc:
                current = store.get(job_id)
                cancelled = bool(current and current.cancelled)
                store.update(
                    job_id,
                    state=JobState.CANCELLED if cancelled else JobState.FAILED,
                    message="Cancelled." if cancelled else "Failed",
                    error=redact_payload({
                        "error": getattr(exc, "message", str(exc)),
                        "remedy": getattr(exc, "remedy", None),
                    }, redact),
                )
            except Exception as exc:  # noqa: BLE001 - nothing may kill the worker
                logger.exception("Unhandled failure in job %s", job_id)
                store.update(job_id, state=JobState.FAILED, message="Failed",
                             error=redact_payload({
                                 "error": "Something went wrong while processing "
                                          "this image.",
                                 "remedy": "This is a bug, not your input. The "
                                           "server log has the details.",
                                 "detail": f"{type(exc).__name__}: {exc}",
                                 "traceback": traceback.format_exc(limit=4),
                             }, redact))
            finally:
                work_queue.task_done()

    thread = threading.Thread(target=worker, name="pipeline-worker", daemon=True)
    thread.start()
    app.state.worker = thread
    app.state.queue = work_queue
    # Exposed so a launcher can load a checkpoint before the first upload
    # arrives; see run_webapp.py --warm-model.
    app.state.models = models
    app.state.store = store
    app.state.scenes_root = scenes_root
    app.state.work_root = root

    @app.exception_handler(WebAppError)
    async def _webapp_error(_request: Request, exc: WebAppError) -> JSONResponse:
        """Return a readable JSON body instead of a stack trace."""
        return JSONResponse(status_code=exc.status_code,
                            content=redact_payload(exc.to_dict(), redact))

    @app.exception_handler(Stage1Error)
    async def _stage1_error(_request: Request, exc: Stage1Error) -> JSONResponse:
        """Surface the pipeline's own typed errors, minus server paths."""
        return JSONResponse(status_code=400, content=redact_payload(
            {"error": exc.message, "remedy": exc.remedy}, redact))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Report that the server is up and how busy it is."""
        recent = store.recent(50)
        return {
            "status": "ok",
            "queued": sum(1 for j in recent if j.state == JobState.QUEUED),
            "running": sum(1 for j in recent if j.state == JobState.RUNNING),
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "accepted_formats": sorted(ALLOWED_SUFFIXES),
        }

    @app.post("/api/upload")
    async def upload(
        image: UploadFile = File(...),
        reference: UploadFile | None = File(None),
        model_size: str = Form("large"),
        max_tile_size: int = Form(1024),
        anchor_count: int = Form(25),
        anchor_strategy: str = Form("stratified"),
        fitter: str = Form("affine"),
        pixel_size_m: float | None = Form(None),
    ) -> dict[str, Any]:
        """Accept an image and queue it for processing.

        Args:
            image: The imagery to reconstruct.
            reference: Optional reference heights for calibration and scoring.
            model_size: Depth Anything V2 checkpoint size.
            max_tile_size: Stage 1 tiling threshold.
            anchor_count: Ground control points to use.
            anchor_strategy: Anchor layout.
            fitter: Tier C fitting method.
            pixel_size_m: Ground sample distance in metres per pixel, for
                imagery that carries no georeferencing. Slope needs a
                horizontal distance, so without it slope stays disabled. A
                georeferenced file states its own and takes precedence.

        Returns:
            The created job's status document.

        Raises:
            WebAppError: If the upload is unusable.
        """
        if not image.filename:
            raise UploadError("No file was selected.", "Choose an image and try again.")
        if model_size not in {"small", "base", "large"}:
            raise WebAppError(f"Unknown model size {model_size!r}.",
                              "Choose small, base or large.")

        job = store.create(image.filename)
        workdir = uploads_root / job.id
        workdir.mkdir(parents=True, exist_ok=True)
        image_path = workdir / _safe_filename(
            image.filename, f"upload{Path(image.filename).suffix.lower()}")

        try:
            _save_upload(image, image_path)
            PipelineRunner.validate_upload(image_path, image.filename)
            reference_path: Path | None = None
            if reference is not None and reference.filename:
                reference_path = workdir / _safe_filename(
                    reference.filename,
                    f"reference{Path(reference.filename).suffix.lower()}")
                _save_upload(reference, reference_path)
                if reference_path.stat().st_size == 0:
                    raise UploadError(
                        f"Your reference file “{reference.filename}” is empty.",
                        "Upload a single-band height raster, or leave it blank "
                        "for relative output.")
        except WebAppError:
            shutil.rmtree(workdir, ignore_errors=True)
            store.update(job.id, state=JobState.FAILED, message="Rejected")
            raise

        pending[job.id] = {
            "image": image_path, "workdir": workdir, "reference": reference_path,
            "options": RunOptions(
                model_size=model_size, max_tile_size=max_tile_size,
                anchor_count=anchor_count, anchor_strategy=anchor_strategy,
                fitter=fitter,
                pixel_size_m=pixel_size_m if pixel_size_m and pixel_size_m > 0
                else None),
        }
        store.update(job.id, workdir=workdir,
                     message="Queued" if work_queue.qsize() else "Starting")
        work_queue.put(job.id)
        return job.to_dict(store.queue_position(job.id))

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        """Return one job's current status.

        Args:
            job_id: Job to look up.

        Returns:
            The status document the browser polls.

        Raises:
            JobNotFoundError: If the id is unknown.
        """
        job = store.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job.to_dict(store.queue_position(job_id))

    @app.get("/api/jobs")
    async def job_list() -> dict[str, Any]:
        """Return recent jobs, newest first."""
        return {"jobs": [j.to_dict(store.queue_position(j.id)) for j in store.recent()]}

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel(job_id: str) -> dict[str, Any]:
        """Mark a job abandoned so the worker stops at the next checkpoint.

        Navigating away does not itself cancel anything: the job finishes and
        its scene stays available, which is friendlier than discarding work the
        user waited for.

        Args:
            job_id: Job to cancel.

        Returns:
            The updated status document.

        Raises:
            JobNotFoundError: If the id is unknown.
        """
        job = store.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        if job.state in (JobState.DONE, JobState.FAILED):
            return job.to_dict()
        store.update(job_id, cancelled=True, message="Cancelling…")
        return (store.get(job_id) or job).to_dict()

    @app.get("/api/scenes/{scene_id}/dsm.tif")
    async def download_dsm(scene_id: str) -> FileResponse:
        """Serve a scene's surface as a downloadable (Geo)TIFF.

        The raster is built from the same ``height.bin`` the viewer draws, so
        the file and the picture cannot disagree. Georeferenced sources carry
        their CRS and transform into the file; sources that had none produce a
        TIFF that states none, rather than one that implies a position.

        Args:
            scene_id: Scene directory name, which for an upload is its job id.

        Returns:
            The file, named so the units are visible before it is opened.

        Raises:
            WebAppError: If the scene is unknown or cannot be exported.
        """
        try:
            scene_dir = safe_scene_dir(scenes_root, scene_id)
            described = scene_geotiff(scene_dir)
        except DsmExportError as exc:
            raise WebAppError(
                redact(str(exc)),
                "Reconstruct the image again, or pick a scene from the gallery.",
                status_code=404,
            ) from exc
        return FileResponse(
            described["path"], media_type="image/tiff",
            filename=described["filename"],
            headers={"X-DSM-Units": described["units"],
                     "X-DSM-Georeferenced": str(described["georeferenced"]).lower()},
        )

    @app.get("/api/scenes/{scene_id}/stages")
    async def scene_stages(scene_id: str) -> dict[str, Any]:
        """Describe one scene as the pipeline that produced it.

        Read-only with respect to the pipeline: every figure comes from the
        scene's own metadata and from the arrays already on disk. The two
        colourised stage images are generated on first request and cached in
        the scene directory, so a scene exported before this view existed still
        describes itself.

        Args:
            scene_id: Scene directory name, which for an upload is its job id.

        Returns:
            The stage-view payload the pipeline page renders.

        Raises:
            WebAppError: If the scene is unknown or cannot be described.
        """
        try:
            scene_dir = safe_scene_dir(scenes_root, scene_id)
            return build_stage_view(scene_dir, uploads_root=uploads_root)
        except (DsmExportError, StageViewError) as exc:
            raise WebAppError(
                redact(str(exc)),
                "Open a scene from the gallery, or reconstruct an image first.",
                status_code=404,
            ) from exc

    @app.get("/pipeline")
    async def pipeline_page() -> FileResponse:
        """Serve the page that shows a scene's four stages side by side."""
        return FileResponse(Path(__file__).parent / "static" / "pipeline.html")

    # Scene payloads must resolve before the viewer's own static mount, so this
    # is registered first.
    app.mount("/viewer/scenes",
              RevalidatedStaticFiles(directory=scenes_root), name="scenes")
    app.mount("/viewer",
              RevalidatedStaticFiles(directory=VIEWER_ROOT, html=True), name="viewer")
    app.mount("/static",
              RevalidatedStaticFiles(directory=Path(__file__).parent / "static"),
              name="static")

    @app.get("/")
    async def index() -> FileResponse:
        """Serve the platform page."""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app
