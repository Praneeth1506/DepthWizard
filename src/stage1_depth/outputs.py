"""Writing Stage 1 artifacts: ``.npy``, preview PNG, GeoTIFF, JSON sidecar.

Four artifacts per input, each with a distinct job:

* ``*_depth.npy`` — the actual deliverable. Full-precision float32, exactly the
  array Stage 2 will calibrate. Nothing is quantised or rescaled on the way in.
* ``*_depth_preview.png`` — a human sanity check, per-image normalised. Never an
  input to anything downstream (see :func:`stage1_depth.colormaps.normalize_for_display`).
* ``*_depth.tif`` — the same float32 array as a GeoTIFF carrying the source
  CRS/transform, written only when the input was georeferenced. This is what
  lets Stage 2's georeferenced branch line the depth grid up against SRTM.
* ``*_stage1.json`` — the reproducibility record.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from .colormaps import apply_colormap, normalize_for_display
from .errors import OutputError
from .logging_utils import get_logger

__all__ = [
    "OutputPaths",
    "build_output_paths",
    "write_depth_npy",
    "write_preview_png",
    "write_depth_geotiff",
    "write_json",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class OutputPaths:
    """Where each artifact for one input image will be written.

    Attributes:
        stem: Input filename stem, used as the prefix for every artifact.
        npy: Full-precision relative depth array.
        preview: Colorized preview PNG.
        geotiff: Georeferenced depth raster (written only for georeferenced
            input; the path is computed regardless so it can be reported).
        metadata: JSON sidecar.
    """

    stem: str
    npy: Path
    preview: Path
    geotiff: Path
    metadata: Path

    def existing(self) -> list[Path]:
        """Return the subset of these paths that already exist on disk."""
        return [p for p in (self.npy, self.preview, self.geotiff, self.metadata) if p.exists()]


def build_output_paths(output_dir: str | Path, stem: str) -> OutputPaths:
    """Compute artifact paths for one input, creating the output directory.

    Args:
        output_dir: Directory to write into; created if missing.
        stem: Input filename stem (``Path.stem``).

    Returns:
        The :class:`OutputPaths` for that input.

    Raises:
        OutputError: If the output directory cannot be created.
    """
    directory = Path(output_dir).expanduser()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError(
            f"Could not create output directory {directory}: {exc}",
            "Check the path and write permissions, or pass a different "
            "--output-dir.",
        ) from exc
    return OutputPaths(
        stem=stem,
        npy=directory / f"{stem}_depth.npy",
        preview=directory / f"{stem}_depth_preview.png",
        geotiff=directory / f"{stem}_depth.tif",
        metadata=directory / f"{stem}_stage1.json",
    )


def write_depth_npy(path: Path, depth: np.ndarray) -> None:
    """Write the relative depth map at full precision.

    Args:
        path: Destination ``.npy`` path.
        depth: Float array of shape ``(height, width)``.

    Raises:
        OutputError: If the file cannot be written.
    """
    try:
        np.save(path, depth.astype(np.float32, copy=False))
    except OSError as exc:
        raise OutputError(f"Could not write {path}: {exc}") from exc


def write_preview_png(
    path: Path,
    depth: np.ndarray,
    colormap: str = "viridis",
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Write a colorized preview of the depth map.

    The normalisation is per-image, so brightness is **not comparable between
    two previews** — see :func:`stage1_depth.colormaps.normalize_for_display`
    for the full caveat. The min/max actually used are returned and recorded in
    the sidecar so the mapping back to stored values stays recoverable.

    Args:
        path: Destination ``.png`` path.
        depth: Float array of shape ``(height, width)``.
        colormap: ``"viridis"`` or ``"turbo"``.
        valid_mask: Optional boolean mask of real-data pixels, excluded from
            the range computation.

    Returns:
        ``{"preview_min": ..., "preview_max": ...}`` — the range mapped onto the
        colour ramp.

    Raises:
        OutputError: If the file cannot be written.
    """
    normalized, low, high = normalize_for_display(depth, valid_mask)
    rgb = apply_colormap(normalized, colormap)
    try:
        Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)
    except (OSError, ValueError) as exc:
        raise OutputError(f"Could not write {path}: {exc}") from exc
    return {"preview_min": low, "preview_max": high}


def write_depth_geotiff(
    path: Path,
    depth: np.ndarray,
    crs: str,
    transform: tuple[float, float, float, float, float, float],
) -> None:
    """Write the depth map as a single-band float32 GeoTIFF.

    The CRS and transform are copied verbatim from the input, so the output
    grid is pixel-aligned with the source imagery. Stage 2 relies on that
    alignment when it resamples a coarse DEM onto this grid — an off-by-one
    origin here would show up as a systematic elevation bias there.

    The band is tagged with the relative-depth convention rather than being
    left unlabelled, because a float32 GeoTIFF named "depth" is otherwise very
    easy to mistake for metres in QGIS.

    Args:
        path: Destination ``.tif`` path.
        depth: Float array of shape ``(height, width)``.
        crs: CRS string from the source raster.
        transform: Source affine transform as a 6-tuple.

    Raises:
        OutputError: If the raster cannot be written.
    """
    array = depth.astype(np.float32, copy=False)
    try:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=array.shape[0],
            width=array.shape[1],
            count=1,
            dtype="float32",
            crs=CRS.from_string(crs),
            transform=Affine(*transform),
            nodata=float("nan"),
            compress="deflate",
            predictor=3,
            tiled=True,
        ) as dataset:
            dataset.write(array, 1)
            dataset.set_band_description(1, "relative_depth_unitless")
            dataset.update_tags(
                stage="1",
                units="none",
                convention=(
                    "Relative inverse depth from Depth Anything V2. Unitless, "
                    "valid only up to an arbitrary per-image affine transform. "
                    "NOT elevation in metres - Stage 2 calibration is required "
                    "before these values mean anything metric."
                ),
            )
    except (RasterioError, OSError, ValueError) as exc:
        raise OutputError(
            f"Could not write GeoTIFF {path}: {exc}",
            "Check the output path is writable and the source CRS is valid.",
        ) from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON document with stable key order and NumPy-safe encoding.

    Args:
        path: Destination ``.json`` path.
        payload: JSON-serialisable mapping. NumPy scalars and arrays are
            converted, so callers can pass computed statistics directly.

    Raises:
        OutputError: If the file cannot be written or the payload cannot be
            serialised.
    """

    def default(value: Any) -> Any:
        """Convert NumPy types the stdlib encoder does not handle."""
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Not JSON-serialisable: {type(value).__name__}")

    try:
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=False, default=default) + "\n",
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as exc:
        raise OutputError(f"Could not write {path}: {exc}") from exc
