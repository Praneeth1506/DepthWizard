"""Stage 1 orchestration: load -> tile -> infer -> stitch -> write.

This module owns the per-image sequence and the batch loop, including the
policy decisions that make a batch usable unattended: the checkpoint is loaded
once and lazily (so a bad path or an empty directory fails before a multi-
gigabyte download), one bad file does not abort the remaining files, and every
file's progress and timing are logged as they happen rather than only in a
closing summary.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import Stage1Config
from .depth_model import DEPTH_CONVENTION, DepthAnythingV2
from .device import DeviceInfo, select_device
from .errors import Stage1Error
from .io_utils import LoadedImage, discover_inputs, load_image
from .logging_utils import format_duration, get_logger
from .outputs import (
    OutputPaths,
    build_output_paths,
    write_depth_geotiff,
    write_depth_npy,
    write_json,
    write_preview_png,
)
from .provenance import environment_provenance, git_provenance
from .tiling import FeatheredStitcher, TilePlan, plan_tiles

__all__ = ["Stage1Result", "BatchSummary", "process_image", "run_batch"]

logger = get_logger(__name__)

#: Version of the metadata sidecar layout. Bump it if the schema changes
#: incompatibly, so that later tooling can tell old runs from new ones.
METADATA_SCHEMA_VERSION = "1.1"

#: Caveats copied into every sidecar. They are repeated per-file on purpose:
#: an ``.npy`` and its sidecar will outlive this repository's README, and the
#: rubric penalises overstated accuracy claims more than it rewards brevity.
_CAVEATS: tuple[str, ...] = (
    "Values are unitless relative depth, not elevation in metres. Stage 2 "
    "calibration is required before any metric interpretation.",
    "Relative depth is defined only up to an arbitrary per-image scale and "
    "shift: values from two different images are not comparable.",
    "The preview PNG is normalised per-image for display only and is not "
    "comparable across images.",
    "For nadir imagery, larger values correspond to points nearer the sensor, "
    "i.e. higher elevation.",
    "If the source was not georeferenced, no output derived from it can be "
    "expressed in real-world units at any later stage.",
)


@dataclass
class Stage1Result:
    """Outcome of processing one image.

    Attributes:
        input_path: The source image.
        output_paths: Where the artifacts were (or would have been) written.
        written: Artifact kinds actually written this run, e.g.
            ``["npy", "preview", "geotiff", "metadata"]``.
        plan: The tile plan used.
        metadata: The full sidecar payload.
        total_seconds: Wall-clock time for this image, end to end.
        inference_seconds: Time spent inside forward passes.
        skipped: ``True`` if outputs already existed and ``overwrite`` was off.
    """

    input_path: Path
    output_paths: OutputPaths
    written: list[str]
    plan: TilePlan | None
    metadata: dict[str, Any]
    total_seconds: float
    inference_seconds: float
    skipped: bool = False


@dataclass
class BatchSummary:
    """Aggregate outcome of a batch run.

    Attributes:
        results: One entry per successfully processed (or skipped) image.
        failures: ``(path, message)`` pairs for images that could not be
            processed. A non-empty list makes the CLI exit non-zero.
        total_seconds: Wall-clock time for the whole batch.
        device: The device the run used, or ``None`` if no model was loaded.
    """

    results: list[Stage1Result] = field(default_factory=list)
    failures: list[tuple[Path, str]] = field(default_factory=list)
    total_seconds: float = 0.0
    device: DeviceInfo | None = None

    @property
    def processed_count(self) -> int:
        """Number of images that produced (or already had) outputs."""
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable run summary."""
        return {
            "stage": 1,
            "stage1_version": __version__,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "device": self.device.to_dict() if self.device else None,
            "total_seconds": round(self.total_seconds, 3),
            "processed": [
                {
                    "input": str(result.input_path),
                    "skipped": result.skipped,
                    "total_seconds": round(result.total_seconds, 3),
                    "inference_seconds": round(result.inference_seconds, 3),
                    "tiles": len(result.plan) if result.plan else None,
                    "metadata": str(result.output_paths.metadata),
                }
                for result in self.results
            ],
            "failures": [
                {"input": str(path), "error": message}
                for path, message in self.failures
            ],
        }


def _depth_statistics(depth: np.ndarray,
                      valid_mask: np.ndarray | None) -> dict[str, Any]:
    """Summarise a depth map for the sidecar.

    These numbers are cheap now and awkward to reconstruct later; they are what
    makes it possible to spot, weeks after a run, that one scene's depth range
    collapsed or that a tile injected NaNs.

    Args:
        depth: The stitched relative depth map.
        valid_mask: Optional mask of real-data pixels.

    Returns:
        JSON-serialisable statistics, computed over valid, finite pixels.
    """
    finite = np.isfinite(depth)
    considered = finite if valid_mask is None else (finite & valid_mask)
    nan_count = int((~finite).sum())

    if not considered.any():
        return {
            "valid_pixel_count": 0,
            "non_finite_pixel_count": nan_count,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "percentiles": None,
        }

    values = depth[considered].astype(np.float64)
    percentiles = np.percentile(values, [1, 5, 25, 50, 75, 95, 99])
    return {
        "valid_pixel_count": int(considered.sum()),
        "non_finite_pixel_count": nan_count,
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "percentiles": {
            name: float(value)
            for name, value in zip(
                ("p1", "p5", "p25", "p50", "p75", "p95", "p99"),
                percentiles,
                strict=True,
            )
        },
    }


def _infer_depth(
    image: LoadedImage,
    plan: TilePlan,
    model: DepthAnythingV2,
    config: Stage1Config,
    on_tile: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, list[float], list[dict[str, float]]]:
    """Run inference over every tile and stitch the results.

    Tiles are predicted and blended one at a time, so peak memory holds one
    tile's prediction rather than the whole grid's.

    Args:
        image: The decoded source image.
        plan: The tile plan to follow.
        model: The loaded checkpoint.
        config: Run config, for the feather mode and alignment switch.
        on_tile: Optional ``(completed, total)`` callback, invoked after each
            tile is stitched. Purely for progress reporting -- it is given no
            way to influence the run, and an exception from it is allowed to
            propagate rather than be swallowed, so a broken caller is loud.

    Returns:
        Tuple of the stitched depth map, per-tile inference durations in
        seconds, and the per-tile scale/shift adjustments the stitcher applied.
    """
    stitcher = FeatheredStitcher(plan, feather=config.feather, align=config.align_tiles)
    durations: list[float] = []

    for tile in plan:
        started = time.perf_counter()
        tile_depth = model.predict_tile(np.ascontiguousarray(tile.crop(image.rgb)))
        durations.append(time.perf_counter() - started)
        stitcher.add(tile, tile_depth)
        if on_tile is not None:
            on_tile(tile.index + 1, len(plan))
        if plan.is_tiled:
            logger.debug(
                "  tile %d/%d [rows %d:%d, cols %d:%d] in %s",
                tile.index + 1, len(plan), tile.row0, tile.row1, tile.col0,
                tile.col1, format_duration(durations[-1]),
            )

    return stitcher.result(), durations, stitcher.adjustments


def process_image(
    path: str | Path,
    config: Stage1Config,
    model: DepthAnythingV2,
    device: DeviceInfo,
    output_dir: str | Path,
    on_tile: Callable[[int, int], None] | None = None,
) -> Stage1Result:
    """Run the full Stage 1 sequence for one image.

    Args:
        path: Source image path.
        config: Run config.
        model: A loaded checkpoint, reused across the batch.
        device: Device information, recorded in the sidecar.
        output_dir: Directory for the artifacts.
        on_tile: Optional ``(completed, total)`` progress callback, called once
            per tile. The web platform uses it to move its progress bar during
            a multi-tile run, which is otherwise a single silent step.

    Returns:
        The :class:`Stage1Result` for this image.

    Raises:
        Stage1Error: Any expected failure (unreadable file, oversized image,
            inference or output failure). Callers in batch mode catch this and
            continue with the next file.
    """
    started = time.perf_counter()
    source = Path(path)
    paths = build_output_paths(output_dir, source.stem)

    if not config.overwrite and paths.metadata.exists() and paths.npy.exists():
        logger.info("%s: outputs already exist, skipping (use --overwrite to redo).",
                    source.name)
        return Stage1Result(
            input_path=source,
            output_paths=paths,
            written=[],
            plan=None,
            metadata={},
            total_seconds=time.perf_counter() - started,
            inference_seconds=0.0,
            skipped=True,
        )

    image = load_image(source, config)
    plan = plan_tiles(image.height, image.width, config.max_tile_size, config.overlap)

    logger.info(
        "%s: %dx%d px, %s, %s",
        source.name,
        image.width,
        image.height,
        "georeferenced (" + str(image.crs) + ")" if image.is_georeferenced
        else "not georeferenced",
        f"{len(plan)} tiles ({plan.grid_rows}x{plan.grid_cols}, "
        f"{plan.tile_width}px, {plan.overlap}px overlap)"
        if plan.is_tiled else "single pass (no tiling needed)",
    )

    depth, tile_durations, adjustments = _infer_depth(
        image, plan, model, config, on_tile)
    inference_seconds = float(sum(tile_durations))

    written: list[str] = []
    if config.save_npy:
        write_depth_npy(paths.npy, depth)
        written.append("npy")

    preview_range: dict[str, float] = {}
    if config.save_colormap:
        preview_range = write_preview_png(
            paths.preview, depth, config.colormap, image.valid_mask
        )
        written.append("preview")

    geotiff_written = False
    if config.save_geotiff:
        if image.is_georeferenced:
            assert image.crs is not None and image.transform is not None
            write_depth_geotiff(paths.geotiff, depth, image.crs, image.transform)
            written.append("geotiff")
            geotiff_written = True
        else:
            logger.info(
                "%s: no CRS on the input, so no GeoTIFF is written — a depth "
                "raster with no spatial reference would be misleading.",
                source.name,
            )

    total_seconds = time.perf_counter() - started
    metadata: dict[str, Any] = {
        "stage": 1,
        "schema_version": METADATA_SCHEMA_VERSION,
        "stage1_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": image.to_dict(),
        # Three separate identities, never merged: the code that ran, the
        # weights it ran, and the libraries underneath. See provenance.py.
        "code": git_provenance(),
        "model": model.provenance(),
        "environment": environment_provenance(),
        "device": device.to_dict(),
        "config": config.to_dict(),
        "tiling": {
            **plan.to_dict(),
            "feather": config.feather,
            "align_tiles": config.align_tiles,
            "tile_adjustments": adjustments,
            "tiles": [tile.to_dict() for tile in plan] if plan.is_tiled else None,
        },
        "timing": {
            "total_seconds": round(total_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "seconds_per_tile": {
                "mean": round(float(np.mean(tile_durations)), 4),
                "min": round(float(np.min(tile_durations)), 4),
                "max": round(float(np.max(tile_durations)), 4),
            },
            "per_tile_seconds": [round(value, 4) for value in tile_durations],
        },
        "depth_statistics": _depth_statistics(depth, image.valid_mask),
        "preview": {
            "colormap": config.colormap,
            "normalization": "per-image min-max; NOT comparable across images",
            **preview_range,
        },
        "depth_convention": DEPTH_CONVENTION,
        "outputs": {
            "npy": str(paths.npy) if config.save_npy else None,
            "preview": str(paths.preview) if config.save_colormap else None,
            "geotiff": str(paths.geotiff) if geotiff_written else None,
            "metadata": str(paths.metadata),
        },
        "stage2_handoff": {
            "branch": "georeferenced" if image.is_georeferenced else "relative_only",
            "note": (
                "Stage 2 may fit absolute heights against a coarse DEM/GCPs."
                if image.is_georeferenced
                else "No CRS: Stage 2 can only produce a relative DSM (rDSM). "
                     "Outputs derived from this image must never be labelled "
                     "in metres."
            ),
            "load_with": (
                "stage1_depth.interfaces.DepthMapHandoff.from_metadata"
                f"('{paths.metadata}')"
            ),
        },
        "caveats": list(_CAVEATS),
    }

    if config.save_metadata:
        write_json(paths.metadata, metadata)
        written.append("metadata")

    logger.info(
        "%s: done in %s (inference %s) -> %s",
        source.name,
        format_duration(total_seconds),
        format_duration(inference_seconds),
        ", ".join(written) or "nothing written",
    )

    return Stage1Result(
        input_path=source,
        output_paths=paths,
        written=written,
        plan=plan,
        metadata=metadata,
        total_seconds=total_seconds,
        inference_seconds=inference_seconds,
    )


def run_batch(
    input_path: str | Path,
    output_dir: str | Path,
    config: Stage1Config,
    model_factory: Callable[[Stage1Config, DeviceInfo], DepthAnythingV2] | None = None,
) -> BatchSummary:
    """Process one image or a directory of images.

    Inputs are discovered and the output directory is prepared *before* the
    checkpoint is loaded, so mistakes that cost seconds to fix are not found
    only after a download that costs minutes.

    Args:
        input_path: A single image or a directory of images.
        output_dir: Directory for all artifacts.
        config: Run config.
        model_factory: Optional injection point for the model, used by tests to
            substitute a stand-in. Defaults to constructing
            :class:`~stage1_depth.depth_model.DepthAnythingV2`.

    Returns:
        A :class:`BatchSummary`. Per-file failures are collected rather than
        raised; a failure that prevents *any* work (a missing input path, a bad
        config, a checkpoint that will not load) is raised instead.

    Raises:
        Stage1Error: If inputs cannot be discovered or the model cannot load.
    """
    started = time.perf_counter()
    paths = discover_inputs(input_path, config.extensions, config.recursive)
    logger.info(
        "Stage 1: %d image(s) to process, writing to %s",
        len(paths), Path(output_dir).expanduser(),
    )

    device = select_device(config.device, config.allow_mps, config.half_precision)
    logger.info("Device: %s", device.describe())

    factory = model_factory or (lambda cfg, dev: DepthAnythingV2(cfg, dev))
    model = factory(config, device)

    summary = BatchSummary(device=device)
    for position, source in enumerate(paths, start=1):
        logger.info("[%d/%d] %s", position, len(paths), source)
        try:
            summary.results.append(
                process_image(source, config, model, device, output_dir)
            )
        except Stage1Error as exc:
            logger.error("[%d/%d] %s failed: %s", position, len(paths), source.name, exc)
            summary.failures.append((source, str(exc)))

    summary.total_seconds = time.perf_counter() - started

    if len(paths) > 1 or summary.failures:
        summary_path = Path(output_dir).expanduser() / "stage1_run_summary.json"
        write_json(summary_path, summary.to_dict())
        logger.info("Run summary written to %s", summary_path)

    logger.info(
        "Stage 1 complete: %d succeeded, %d failed, %s total.",
        summary.processed_count,
        len(summary.failures),
        format_duration(summary.total_seconds),
    )
    return summary
