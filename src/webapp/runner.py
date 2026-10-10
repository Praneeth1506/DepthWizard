"""Drive the existing pipeline for one uploaded image.

Every stage is called through its existing module. Nothing about depth
estimation, calibration or scoring is reimplemented here: this file decides
*which* path an upload takes and reports progress, and that is all it does.

The branch logic, which the UI mirrors back to the user:

* **Reference heights supplied** -> Tier C GCP anchoring gives absolute metres.
  This works with or without georeferencing, because control points carry their
  own scale.
* **Georeferenced but no reference heights** -> DEM anchoring against a coarse
  DEM (GLO-30 or SRTM) gives absolute metres, capped at that DEM's own vertical
  accuracy, which is reported alongside. If the DEM cannot be fetched or fitted
  the output falls back to relative and the user is told why, rather than being
  handed a relative map labelled in metres.
* **Neither** -> relative (rDSM) only, stated plainly.

Note the order: **reference heights are checked first and the CRS is not
consulted on that path at all**, so non-georeferenced imagery with supplied
reference heights does get absolute metres. That is the branch every GAMUS
number in ``docs/PROJECT_CONTEXT.md`` section 4.2 came from.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stage1_depth import Stage1Config, load_image, select_device
from stage1_depth.depth_model import DepthAnythingV2
from stage1_depth.pipeline import process_image
from stage1_depth.tiling import plan_tiles
from stage2_calibration import (
    CalibrationError,
    GCPCalibrator,
    NotGeoreferencedError,
    SRTMCalibrator,
)
from validation import GamusGroundTruth, MaskRule, Prediction, apply_mask, evaluate

from .dsm_export import describe_download
from .errors import UnsupportedInputError, WebAppError
from .jobs import JobStep

__all__ = ["RunOptions", "PipelineRunner", "ModelCache"]

logger = logging.getLogger("webapp.runner")

#: Fallback accuracy ceiling, used only if a DEM source fails to declare its
#: own. Every shipped source declares one (SRTM 16 m, Copernicus GLO-30 4 m), so
#: the calibration's figure is what actually reaches the UI -- hardcoding 16 m
#: here would silently staple SRTM's ceiling onto a more accurate DEM.
SRTM_CEILING: float = 16.0


def _dem_label(dem_source: str) -> str:
    """Return a short human name for the DEM behind a number.

    User-facing copy has to name the DEM that actually ran. This used to be the
    literal string "SRTM" everywhere, which survived the source becoming
    pluggable and produced a card reading "SRTM's own vertical accuracy is about
    4 m" -- wrong product, right number, and the kind of provenance error this
    project keeps a MANIFEST to avoid.

    Args:
        dem_source: The provenance string recorded by the DEM source.

    Returns:
        A short label such as ``"Copernicus GLO-30"`` or ``"SRTM"``.
    """
    if "GLO-30" in dem_source:
        return "Copernicus GLO-30"
    if "SRTM" in dem_source:
        return "SRTM"
    return "the reference DEM"

#: Where the progress bar sits while the checkpoint loads, which happens once
#: per server start and costs around 13 s for Large. It is reported as its own
#: step because it is not inference and does not scale with the image: a bar
#: that says "running Depth Anything V2" for 13 s before the first pixel is
#: processed is describing the wrong thing.
CHECKPOINT_PROGRESS: float = 0.10

#: Fraction of the whole run that Stage 1 inference occupies on the progress
#: bar. Tile completions are spread across this band so the bar keeps moving
#: through the longest step; the numbers either side are where Stage 2 and the
#: export pick up, and must stay in step with the ``report`` calls below.
STAGE1_PROGRESS_START: float = 0.15
STAGE1_PROGRESS_END: float = 0.60

#: Extensions the problem statement names.
ALLOWED_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff"})


@dataclass
class RunOptions:
    """Per-upload settings chosen in the UI.

    Attributes:
        model_size: Depth Anything V2 checkpoint size.
        max_tile_size: Stage 1 tiling threshold.
        anchor_count: Ground control points for Tier C, when reference heights
            are supplied.
        anchor_strategy: Anchor layout.
        fitter: Tier C fitting method.
        pixel_size_m: Ground sample distance of the imagery, metres per pixel.
            Needed for slope measurement in the viewer; ``None`` leaves slope
            disabled rather than guessing a scale.
    """

    model_size: str = "large"
    max_tile_size: int = 1024
    anchor_count: int = 25
    anchor_strategy: str = "stratified"
    fitter: str = "affine"
    pixel_size_m: float | None = None


class ModelCache:
    """Holds one loaded checkpoint per size, so uploads after the first are fast.

    Loading Depth Anything V2 Large costs several seconds; doing it per upload
    would dominate the wait for every image after the first.
    """

    def __init__(self) -> None:
        """Start with nothing loaded."""
        self._models: dict[str, DepthAnythingV2] = {}
        self._device = None
        # The worker thread is not the only caller any more: run_webapp.py can
        # load a checkpoint at start-up so the first upload does not pay for
        # it. Two threads racing to load the same multi-gigabyte model would
        # hold two copies of it in memory at once.
        self._lock = threading.Lock()

    def get(self, config: Stage1Config) -> tuple[DepthAnythingV2, Any]:
        """Return a loaded model and its device, loading on first use.

        Args:
            config: Stage 1 config naming the checkpoint.

        Returns:
            ``(model, device_info)``.
        """
        with self._lock:
            if self._device is None:
                self._device = select_device(config.device, config.allow_mps)
            key = config.resolved_model_id
            if key not in self._models:
                self._models[key] = DepthAnythingV2(config, self._device)
            return self._models[key], self._device

    def is_loaded(self, config: Stage1Config) -> bool:
        """Whether this checkpoint is already in memory.

        Read without the lock on purpose: this is only used to decide whether
        to tell the user a load is coming, and waiting on the lock here would
        block that message behind the very load it describes. The worst a
        stale answer costs is one progress line that turns out to be
        unnecessary.

        Args:
            config: Stage 1 config naming the checkpoint.

        Returns:
            ``True`` if a later :meth:`get` will return immediately.
        """
        return config.resolved_model_id in self._models


class PipelineRunner:
    """Runs upload -> Stage 1 -> Stage 2 -> scene, reporting progress."""

    def __init__(self, models: ModelCache, scenes_root: Path,
                 dem_source: Any = None) -> None:
        """Create a runner.

        Args:
            models: Shared checkpoint cache.
            scenes_root: Directory the viewer serves scenes from.
            dem_source: DEM source for DEM anchoring. ``None`` uses the public
                Copernicus GLO-30 tiles. Injected by tests so the suite never touches the
                network.
        """
        self.models = models
        self.scenes_root = scenes_root
        self.dem_source = dem_source

    @staticmethod
    def validate_upload(path: Path, filename: str) -> None:
        """Reject an upload that cannot possibly be processed.

        Checked before any model work so that an obvious mistake costs the user
        no waiting.

        Args:
            path: Saved upload on disk.
            filename: Original filename, used for the suffix check.

        Raises:
            UnsupportedInputError: If the extension is not a supported format.
            WebAppError: If the file is empty.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise UnsupportedInputError(
                f"“{filename}” is not a supported image format"
                f"{f' ({suffix} files are not accepted)' if suffix else ''}.",
                "Upload a PNG or JPEG for relative output, or a GeoTIFF if your "
                "imagery is georeferenced.",
            )
        if not path.is_file() or path.stat().st_size == 0:
            raise WebAppError(
                f"“{filename}” is empty (0 bytes).",
                "The upload may have been interrupted. Try again.",
            )

    def run(
        self,
        job_id: str,
        image_path: Path,
        workdir: Path,
        options: RunOptions,
        reference_path: Path | None,
        report: Callable[[JobStep, float, str], None],
        is_cancelled: Callable[[], bool],
    ) -> dict[str, Any]:
        """Process one upload end to end.

        Args:
            job_id: Job identifier; also the scene directory name.
            image_path: Saved upload.
            workdir: Scratch directory for this job.
            options: UI-chosen settings.
            reference_path: Optional reference height raster (``.npy`` or a
                GeoTIFF), used for calibration anchors and validation.
            report: Progress callback ``(step, fraction, message)``.
            is_cancelled: Returns ``True`` if the client abandoned the job.

        Returns:
            The result payload shown in the UI.

        Raises:
            Stage1Error: Any expected pipeline failure, surfaced verbatim.
            WebAppError: Any web-layer failure.
        """
        timings: dict[str, float] = {}
        started = time.perf_counter()

        report(JobStep.INSPECTING, 0.04, "Reading image and checking georeferencing")
        config = Stage1Config(
            model_size=options.model_size, max_tile_size=options.max_tile_size)
        loaded = load_image(image_path, config)
        plan = plan_tiles(loaded.height, loaded.width,
                          config.max_tile_size, config.overlap)
        timings["inspect"] = time.perf_counter() - started

        reference = self._load_reference(reference_path, (loaded.height, loaded.width))

        if is_cancelled():
            raise WebAppError("Cancelled before Stage 1 started.", status_code=499)

        tile_note = (f"{len(plan)} tiles" if plan.is_tiled else "single pass")
        stage1_started = time.perf_counter()
        # Said before the load starts, not after: this is the longest wait in
        # the whole run on a cold server, and it is the one the user is least
        # able to guess the reason for.
        if not self.models.is_loaded(config):
            report(JobStep.STAGE1, CHECKPOINT_PROGRESS,
                   f"Loading the Depth Anything V2 ({options.model_size}) "
                   "checkpoint — once per server start")
        model, device = self.models.get(config)
        report(JobStep.STAGE1, STAGE1_PROGRESS_START,
               f"Running Depth Anything V2 ({options.model_size}) — "
               f"{loaded.width}×{loaded.height}, {tile_note}")

        def on_tile(done: int, total: int) -> None:
            """Report one finished tile, and stop early if the job was abandoned.

            A multi-tile pass is the longest single step in the run, and
            without this the bar sat at its starting value for the whole of it.
            The tile count is the honest unit of progress here: it is what the
            work is actually divided into.
            """
            span = STAGE1_PROGRESS_END - STAGE1_PROGRESS_START
            report(
                JobStep.STAGE1,
                STAGE1_PROGRESS_START + span * (done / max(total, 1)),
                f"Depth Anything V2 ({options.model_size}) — tile {done} of {total}"
                if total > 1 else
                f"Depth Anything V2 ({options.model_size}) — single pass complete",
            )
            # Checked per tile rather than only between stages: a cancelled job
            # that keeps running holds the queue against the next upload.
            if is_cancelled():
                raise WebAppError(f"Cancelled during Stage 1, after {done} of "
                                  f"{total} tiles.", status_code=499)

        stage1 = process_image(image_path, config, model, device,
                               workdir / "stage1", on_tile=on_tile)
        timings["stage1"] = time.perf_counter() - stage1_started

        depth = np.load(stage1.output_paths.npy)

        if is_cancelled():
            raise WebAppError("Cancelled after Stage 1.", status_code=499)

        report(JobStep.STAGE2, 0.62, "Calibrating relative depth")
        stage2_started = time.perf_counter()
        calibration = self._calibrate(depth, reference, options, job_id, loaded)
        timings["stage2"] = time.perf_counter() - stage2_started

        report(JobStep.EXPORT, 0.80, "Building the 3D scene")
        export_started = time.perf_counter()
        # The calibration already knows what it can promise — the SRTM path
        # carries its 16 m ceiling — and without this the scene was written
        # with no accuracy context at all, so every measurement in the viewer
        # read "unknown error" even on a calibrated scene.
        scene = self._export(job_id, calibration, loaded, image_path, workdir,
                             reference, options,
                             accuracy_context=calibration.get("accuracy_context"))
        timings["export"] = time.perf_counter() - export_started

        validation: dict[str, Any] | None = None
        if reference is not None:
            report(JobStep.VALIDATION, 0.92, "Comparing against your reference heights")
            validation_started = time.perf_counter()
            validation = self._validate(
                job_id, calibration, reference, workdir, options, depth)
            timings["validation"] = time.perf_counter() - validation_started
            # A measured residual against real reference heights beats any
            # a-priori ceiling, so it replaces it once it exists. Validation
            # deliberately runs after the export — a scoring failure must not
            # cost the user their scene — so the scene is amended in place.
            self._amend_accuracy(job_id, scene, validation)

        timings["total"] = time.perf_counter() - started
        report(JobStep.COMPLETE, 1.0, "Done")

        return {
            "scene_id": job_id,
            "scene_url": f"/viewer/?scene={job_id}",
            # What the download button offers, described by the exporter rather
            # than by the UI, so the label and the file cannot drift apart.
            "download": {"url": f"/api/scenes/{job_id}/dsm.tif",
                         **describe_download(scene)},
            "input": {
                "width": loaded.width,
                "height": loaded.height,
                "reader": loaded.reader,
                "is_georeferenced": loaded.is_georeferenced,
                "crs": loaded.crs,
                "tiles": len(plan),
                "is_tiled": plan.is_tiled,
                "pixel_size_m": loaded.pixel_size_m,
            "notes": loaded.notes,
                "band_selection": loaded.band_selection_reason,
            },
            "calibration": calibration["summary"],
            "scene": {
                "units": scene["units"],
                "units_label": scene["units_label"],
                "statistics": scene["statistics"],
                "invalid_pixels": scene["statistics"]["invalid_pixels"],
            },
            "validation": validation,
            "timings": {k: round(v, 3) for k, v in timings.items()},
            "stage1_config": stage1.metadata.get("config"),
        }

    def _load_reference(
        self, path: Path | None, shape: tuple[int, int]
    ) -> np.ndarray | None:
        """Load and shape-check an optional reference height raster.

        Args:
            path: Reference file, ``.npy`` or a raster readable by rasterio.
            shape: ``(height, width)`` the prediction will have.

        Returns:
            Float32 reference heights, or ``None`` if none was supplied.

        Raises:
            WebAppError: If it cannot be read or does not match the image grid.
        """
        if path is None:
            return None
        try:
            if path.suffix.lower() == ".npy":
                reference = np.load(path)
            else:
                import rasterio

                with rasterio.open(path) as dataset:
                    reference = dataset.read(1)
        except Exception as exc:  # noqa: BLE001 - any read failure is the user's answer
            raise WebAppError(
                f"Your reference height file could not be read: {exc}",
                "Supply a single-band GeoTIFF or a NumPy .npy array of heights "
                "in metres, on the same pixel grid as the image.",
            ) from exc

        reference = np.asarray(reference, dtype=np.float32)
        if reference.ndim != 2:
            raise WebAppError(
                f"Reference heights must be a single 2-D band, got shape "
                f"{reference.shape}.",
                "Export one band of heights and try again.",
            )
        if reference.shape != shape:
            raise WebAppError(
                f"Reference heights are {reference.shape[1]}×{reference.shape[0]} "
                f"but the image is {shape[1]}×{shape[0]}.",
                "They must cover the same pixel grid, otherwise the comparison "
                "would be between different places.",
            )
        return reference

    def _calibrate(
        self, depth: np.ndarray, reference: np.ndarray | None,
        options: RunOptions, job_id: str, loaded: Any = None,
    ) -> dict[str, Any]:
        """Turn relative depth into the best available height product.

        Args:
            depth: Stage 1 relative depth.
            reference: Optional reference heights for GCP anchoring.
            options: UI settings.
            job_id: Used to seed anchor selection per job.
            loaded: The decoded source image, for its CRS and transform.

        Returns:
            A dict with ``heights``, ``units``, ``anchor_mask`` and ``summary``.

        Raises:
            WebAppError: If calibration was requested but could not run.
        """
        if reference is None and loaded is not None and loaded.is_georeferenced:
            # Georeferenced with no reference heights: this is exactly the case
            # SRTM anchoring exists for.
            try:
                srtm = SRTMCalibrator(
                    source=self.dem_source,
                    n_anchors=max(options.anchor_count, 200),
                    strategy=options.anchor_strategy,
                    fitter_name=options.fitter,
                ).calibrate(depth, loaded.crs, loaded.transform, job_id)
            except (CalibrationError, NotGeoreferencedError) as exc:
                logger.warning("SRTM anchoring failed for %s: %s", job_id, exc)
                relative = self._relative_result(str(exc))
                relative["heights"] = depth
                return relative
            return {
                "heights": srtm.height_map,
                "units": "metres",
                "anchor_mask": srtm.anchor_mask,
                "accuracy_context": {
                    "rmse": srtm.accuracy_ceiling_m,
                    "source": (
                        f"{_dem_label(srtm.dem_source)} vertical accuracy ceiling "
                        "(not a measured fit residual)"
                    ),
                },
                "summary": {
                    "path": "srtm",
                    "units": "metres",
                    "absolute_available": True,
                    "anchors": srtm.calibration.anchors.to_dict(),
                    "transform": srtm.calibration.transform.to_dict(),
                    "fallback_reason": srtm.calibration.fallback_reason,
                    "dem_source": srtm.dem_source,
                    "anchor_policy": srtm.anchor_policy,
                    "accuracy_ceiling_m": srtm.accuracy_ceiling_m,
                    "diagnostics": srtm.diagnostics,
                    "dem_is_surface_model": srtm.dem_is_surface_model,
                    "dem_datum": srtm.dem_datum,
                    "dem_label": _dem_label(srtm.dem_source),
                    "reason": (
                        f"Scale was fitted against {_dem_label(srtm.dem_source)} 30 m "
                        f"elevation at {srtm.diagnostics['anchors_used']} anchor points. "
                        f"Output is absolute elevation above the DEM's datum "
                        f"({srtm.dem_datum}), a DSM, not height above local ground."
                    ),
                    "ceiling_note": (
                        f"{_dem_label(srtm.dem_source)}'s own vertical accuracy is about "
                        f"{srtm.accuracy_ceiling_m:g} m, so nothing derived from this "
                        "path is better than that — however small the fit residual looks."
                    ),
                },
            }

        if reference is None:
            # Neither reference heights nor a CRS: the relative branch, and the
            # only one where nothing can be said in metres. The note comes from
            # _relative_result so that both routes into this state explain it
            # the same way -- this copy used to claim SRTM anchoring was "not
            # implemented", which stopped being true when it was built and read
            # as a missing feature beside the SRTM-anchored scene next to it.
            relative = self._relative_result()
            relative["heights"] = depth
            return relative

        rule = MaskRule()
        eligible = apply_mask(reference, None, rule).valid
        if not eligible.any():
            raise WebAppError(
                "Every pixel of your reference heights was rejected as invalid "
                "or fill, so no control points could be taken from it.",
                "Check that the reference raster contains real height values.",
            )
        try:
            calibrator = GCPCalibrator(
                n_anchors=options.anchor_count, strategy=options.anchor_strategy,
                fitter_name=options.fitter)
            calibration = calibrator.calibrate(depth, reference, eligible, job_id)
        except CalibrationError as exc:
            raise WebAppError(
                f"Calibration could not run: {exc}",
                "Try fewer control points, or check the reference raster.",
            ) from exc

        return {
            "heights": calibration.height_map,
            "units": "metres",
            "anchor_mask": calibration.anchor_mask,
            "summary": {
                "path": "gcp",
                "units": "metres",
                "absolute_available": True,
                "anchors": calibration.anchors.to_dict(),
                "transform": calibration.transform.to_dict(),
                "fallback_reason": calibration.fallback_reason,
                "reason": (
                    f"Scale was fitted from {len(calibration.anchors)} ground "
                    "control points sampled from your reference heights. Those "
                    "pixels are excluded from the accuracy figures below."
                ),
            },
        }

    def _relative_result(self, srtm_note: str | None = None) -> dict[str, Any]:
        """Build the relative-only calibration result.

        Args:
            srtm_note: Why DEM anchoring was unavailable, when it was tried.

        Returns:
            The calibration payload for an uncalibrated relative surface.
        """
        return {
            "heights": None,
            "units": "relative",
            "anchor_mask": None,
            "summary": {
                "path": "none",
                "units": "relative",
                "absolute_available": False,
                "reason": (
                    "No reference heights were supplied, so there is nothing to fix "
                    "the scale against. The output is a relative surface (rDSM): its "
                    "shape is meaningful, its values are unitless and are NOT metres."
                ),
                "srtm_note": srtm_note or (
                    # Product-neutral on purpose. The source is pluggable and
                    # defaults to Copernicus GLO-30, so naming SRTM here told a
                    # user their image had missed a path that would not have
                    # run SRTM at all -- the same provenance error as a card
                    # reading "SRTM" beside a GLO-30 number.
                    "DEM anchoring needs georeferencing to locate the overlapping "
                    "DEM tile. This image has none."
                ),
            },
        }

    def _export(
        self, job_id: str, calibration: dict[str, Any], loaded: Any,
        image_path: Path, workdir: Path, reference: np.ndarray | None,
        options: RunOptions, accuracy_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write the viewer scene for this job.

        Args:
            job_id: Scene directory name.
            calibration: Output of :meth:`_calibrate`.
            loaded: The decoded source image.
            image_path: Path to the original upload.
            workdir: Job scratch directory.
            reference: Optional reference heights, used to locate no-data.
            options: UI settings, carrying the ground sample distance.
            accuracy_context: Measured error for this scene, if known.

        Returns:
            The scene metadata that was written.
        """
        import sys

        tools = Path(__file__).resolve().parents[2] / "tools"
        if str(tools) not in sys.path:
            sys.path.insert(0, str(tools))
        from export_for_viewer import export_scene

        # Named after the upload so the viewer's scene picker shows something
        # the user recognises rather than a generic "heights".
        safe_stem = "".join(
            ch for ch in Path(image_path.name).stem if ch.isalnum() or ch in "._-"
        )[:48] or "scene"
        heights_path = workdir / f"{safe_stem}.npy"
        np.save(heights_path, calibration["heights"].astype(np.float32))

        # The texture must be a plain image on the same grid. GeoTIFFs and
        # 16-bit rasters are normalised by Stage 1's loader, so the decoded RGB
        # is used rather than the original file.
        from PIL import Image

        texture_path = workdir / "texture.png"
        Image.fromarray(loaded.rgb, mode="RGB").save(texture_path, format="PNG")

        # A prediction contains no fill marker of its own, so no-data has to
        # come from the reference when there is one.
        invalid_from = None
        if reference is not None:
            invalid_from = workdir / "reference.npy"
            np.save(invalid_from, reference)

        # Carried through only when the source raster had it. This is what
        # lets the finished scene be downloaded as a GeoTIFF that sits in the
        # right place on a map; without it the download states no CRS rather
        # than guessing one.
        georeferencing = None
        if loaded.is_georeferenced and loaded.crs and loaded.transform:
            georeferencing = {
                "crs": str(loaded.crs),
                "crs_label": str(loaded.crs),
                # An affine.Affine iterates to NINE values -- the last row of
                # the matrix is (0, 0, 1) -- and a GeoTIFF wants the first six.
                # Taking all of them wrote a transform nothing could read back.
                "transform": [float(v) for v in tuple(loaded.transform)[:6]],
                "source": "source raster, carried through Stage 1 unchanged",
            }

        scene = export_scene(
            heights_path, texture_path, self.scenes_root / job_id,
            calibration["units"], labels_path=None,
            apply_masking=True, invalid_from=invalid_from,
            provenance={"job_id": job_id, "source_filename": image_path.name},
            georeferencing=georeferencing,
            # Prefer the raster's own transform: a georeferenced file already
            # states its ground sample distance, and a hand-supplied value
            # would be wrong on any imagery but the one it was typed for.
            pixel_size_m=(options.pixel_size_m or loaded.pixel_size_m),
            accuracy_context=accuracy_context,
        )
        self._refresh_index()
        return scene

    def _amend_accuracy(
        self, job_id: str, scene: dict[str, Any],
        validation: dict[str, Any] | None,
    ) -> None:
        """Write a measured RMSE into an already-exported scene.

        Args:
            job_id: Scene directory name.
            scene: The scene metadata returned by the export, updated in place.
            validation: The trimmed validation report, if scoring ran.

        Returns:
            None.
        """
        import json

        overall = (validation or {}).get("overall") or {}
        rmse = overall.get("rmse")
        if rmse is None or not np.isfinite(rmse):
            return
        context = {
            "rmse": float(rmse),
            "source": "measured against the supplied reference heights",
        }
        scene["accuracy_context"] = context
        path = self.scenes_root / job_id / "scene.json"
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            document["accuracy_context"] = context
            path.write_text(json.dumps(document, indent=2) + chr(10), encoding="utf-8")
        except (OSError, ValueError) as exc:
            # The scene itself is fine; only the uncertainty note is missing.
            logger.warning("Could not record accuracy for %s: %s", job_id, exc)

    def _refresh_index(self) -> None:
        """Rewrite scenes/index.json so the viewer's picker lists every job.

        Best effort: a failure here costs the dropdown an entry, and must
        never fail an otherwise successful reconstruction.
        """
        import json

        try:
            entries = []
            for candidate in sorted(self.scenes_root.iterdir()):
                meta = candidate / "scene.json"
                if not meta.is_file():
                    continue
                data = json.loads(meta.read_text(encoding="utf-8"))
                entries.append({
                    "dir": candidate.name, "name": data.get("name", candidate.name),
                    "units": data.get("units"), "width": data.get("width"),
                    "height": data.get("height"),
                    # Carried through so the gallery can keep the curated demo
                    # scenes separate from whatever this session uploaded, and
                    # so tools/reset_gallery.py knows what it may delete.
                    "curated": bool(data.get("curated")),
                })
            entries.sort(key=lambda e: (not e["curated"], e["dir"]))
            (self.scenes_root / "index.json").write_text(
                json.dumps({"scenes": entries}, indent=2) + chr(10), encoding="utf-8")
        except (OSError, ValueError):
            pass

    def _validate(
        self, job_id: str, calibration: dict[str, Any], reference: np.ndarray,
        workdir: Path, options: RunOptions, depth: np.ndarray,
    ) -> dict[str, Any]:
        """Score the calibrated prediction with the validation harness.

        The harness is used exactly as the command line uses it, so a number in
        the browser is the same number ``run_validation.py`` would print. In
        particular the control points are excluded, so the fit is never scored
        against the pixels that chose it.

        Args:
            job_id: Used as the tile stem.
            calibration: Output of :meth:`_calibrate`.
            reference: Reference heights in metres.
            workdir: Job scratch directory.
            options: UI settings, recorded in the report.
            depth: Raw Stage 1 relative depth, used for the structural
                correlation.

        Returns:
            A trimmed report for the UI, plus the harness's own document.
        """
        truth_dir = workdir / "truth"
        truth_dir.mkdir(parents=True, exist_ok=True)
        stem = f"scene_{job_id}"
        np.save(truth_dir / f"{stem}_ndsm.npy", reference.astype(np.float32))
        # No land-cover labels are supplied with an arbitrary upload, so the
        # per-class breakdown is genuinely unavailable rather than empty. Zeros
        # plus exclude_unlabeled=False keeps every pixel in the overall figure
        # without inventing a class for any of them.
        np.save(truth_dir / f"{stem}_labels.npy",
                np.zeros(reference.shape, dtype=np.uint8))

        # The default 10,000-pixel floor is sized for 1024x1024 GAMUS tiles.
        # An uploaded image may legitimately be smaller, and silently producing
        # no validation at all would look like the feature was broken.
        pixels = int(reference.size)
        rule = MaskRule(
            exclude_unlabeled=False,
            min_valid_pixels=min(10_000, max(100, pixels // 10)),
        )
        ground_truth = GamusGroundTruth(truth_dir)
        anchor_mask = calibration["anchor_mask"]
        heights = calibration["heights"]

        def predictor(tile_stem: str, shape: tuple[int, int]) -> Prediction:
            """Return the calibrated heights as the prediction."""
            return Prediction(heights, "metres", tile_stem,
                              producer=f"Tier C GCP ({options.anchor_count} anchors)")

        report = evaluate(
            predictor, ground_truth, [stem], rule,
            producer=f"Tier C GCP, {options.anchor_count} anchors, {options.fitter}",
            exclude_pixels=(lambda _s: anchor_mask) if anchor_mask is not None else None,
        )
        document = report.to_dict()

        # A single uploaded scene has no cities; the harness groups by the stem
        # prefix, so its one group is relabelled for the UI.
        groups = document["per_city"]
        overall = next(iter(groups.values()))["overall"] if groups else None
        skipped = document["tiles_skipped"]
        unavailable_reason = None
        if overall is None:
            unavailable_reason = (
                skipped[0]["reason"] if skipped
                else "No pixels survived masking, so there was nothing to score."
            )
        # Correlation is reported from the RAW Stage 1 depth rather than from
        # the calibrated prediction. The two are identical whenever the affine
        # fit is non-degenerate, because correlation is invariant under an
        # affine transform -- but when the inverted-fit guard substitutes a
        # constant, the prediction has zero variance and its correlation is
        # undefined. That is exactly the case where the figure matters most, so
        # taking it from Stage 1 keeps it available. See PROJECT_CONTEXT 4.4.
        scored = apply_mask(reference, None, rule).valid
        if calibration["anchor_mask"] is not None:
            scored = scored & ~calibration["anchor_mask"]
        stage1_correlation: float | None = None
        if scored.sum() >= 100:
            a = depth[scored].astype(np.float64)
            b = reference[scored].astype(np.float64)
            if a.std() > 0 and b.std() > 0:
                stage1_correlation = float(np.corrcoef(a, b)[0, 1])

        return {
            "overall": overall,
            "stage1_correlation": stage1_correlation,
            "prediction_is_constant": bool(
                overall is not None and (overall.get("pred_std") or 0.0) < 1e-6),
            "unavailable_reason": unavailable_reason,
            "per_class_available": False,
            "per_class_note": (
                "Per-class accuracy needs land-cover labels, which an uploaded "
                "image does not carry. Only a whole-scene figure is available."
            ),
            "masking": document["masking"],
            "tiles_skipped": document["tiles_skipped"],
            "report": document,
        }
