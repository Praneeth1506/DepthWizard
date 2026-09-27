"""Tier C, DEM-anchoring path: anchor relative depth to a coarse DEM.

.. note::
   This module is still named ``srtm`` for its history, but the calibration has
   been source-agnostic since Copernicus GLO-30 was added: the DEM arrives
   through the :class:`~stage2_calibration.dem.DEMSource` protocol and the
   calibrator reads its accuracy ceiling and its terrain/surface flag off the
   source. :class:`DEMCalibrator` is the honest name and is an alias of
   :class:`SRTMCalibrator`, which is kept because it is what the platform, the
   tests and the recorded results all refer to.


This is the georeferenced branch the problem statement asks for: *"a lower
resolution DEM source such as SRTM 30 m may be used to map scale-agnostic depth
features to absolute metric elevations"*.

Mechanically it is the GCP path with a different source of anchor values, so it
reuses that machinery wholesale -- pluggable fitters, anchor strategies, the
circularity guard and the inverted-fit fallback all come from
:mod:`stage2_calibration.gcp`. The SRTM-specific work is fetching the DEM,
resampling it onto the image grid, and choosing *where* to put anchors.

**The ground-versus-surface problem, which shapes the design.** This is a
property of the *DEM source*, and the two shipped sources sit on opposite sides
of it: SRTM is a bare-terrain product, Copernicus GLO-30 is a DSM that includes
buildings and vegetation. With a terrain source the problem is at its worst.
SRTM posts every 30 m, so a single cell averages roofs, streets and gardens: it
cannot see an individual building. Stage 1 depth at sub-metre resolution can.
Fitting one against the other therefore compares a smoothed terrain signal with
a detailed surface signal, and the consequence is directional rather than
random:

* Where relief dominates building height -- hills, valleys, mountains -- both
  sides are driven by the same signal and the fit is meaningful.
* Over flat urban ground SRTM is nearly constant while the depth map swings
  with every rooftop. The fit is then ill-conditioned, and the failure mode is
  the near-zero or negative scale already documented in
  ``docs/PROJECT_CONTEXT.md`` section 4.4.

So against a **terrain** DEM anchors are restricted to **ground-like pixels**
(:func:`ground_like_mask`), which compares like with like. The output remains an
absolute DSM: the transform is fitted on terrain and then applied to the whole
depth map, so roofs rise above the fitted ground surface.

Against a **surface** DEM that restriction has nothing to fix and costs good
anchors, so it is off. ``prefer_ground`` therefore defaults to **the inverse of
the source's ``is_surface_model`` flag** rather than to a constant
(2026-09-27) -- see :meth:`SRTMCalibrator._ground_preference`. This was settled
by measurement, not by argument: across five georeferenced scenes, restricting
anchors lost 10 of 10 comparisons and flipped one scene's beat-the-baseline
verdict on its own (``docs/PROJECT_CONTEXT.md`` section 4.8). An explicit bool
still overrides it.

**Default source: Copernicus GLO-30** (2026-09-27). SRTM remains available and
supported as a fallback -- :class:`~stage2_calibration.dem.SkadiSRTMSource` --
but nothing measured this project favours it as the default: on high-relief
scenes the bottleneck is Stage 1 rather than the DEM so the choice cannot hurt,
and on low-relief scenes GLO-30 measurably helps (section 4.8).

**Accuracy ceiling.** Read off the source, not hardcoded here: <4 m (LE90) for
GLO-30, ~16 m for SRTM. Nothing from this path may be presented as better than
its source's ceiling, whatever the fit residual says.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .anchors import AnchorStrategy
from .dem import CopernicusGLO30Source, DEMSource, DEMTile
from .errors import CalibrationError, NotGeoreferencedError
from .gcp import GCPCalibration, GCPCalibrator

__all__ = [
    "SRTMCalibrator",
    "DEMCalibrator",
    "SRTMCalibration",
    "SRTM_VERTICAL_ACCURACY_M",
    "resample_to_grid",
    "ground_like_mask",
]

logger = logging.getLogger("stage2_calibration.srtm")

#: SRTM's documented vertical accuracy, in metres (USGS). A hard floor on any
#: result from this path, regardless of how small the anchor residual is.
SRTM_VERTICAL_ACCURACY_M: float = 16.0


@dataclass
class SRTMCalibration:
    """A calibration fitted against a coarse DEM.

    Attributes:
        calibration: The underlying GCP-style fit, carrying the transform,
            anchors and any inverted-fit fallback.
        dem_reference: The DEM resampled onto the image grid, in metres.
        dem_source: Provenance of the DEM.
        anchor_policy: How anchor locations were restricted.
        accuracy_ceiling_m: The floor below which no claim may be made, taken
            from the DEM source rather than assumed to be SRTM's.
        dem_is_surface_model: Whether the reference DEM included buildings and
            vegetation. Changes what the ground-versus-surface caveat says.
        dem_datum: The vertical datum the calibrated heights inherit.
    """

    calibration: GCPCalibration
    dem_reference: np.ndarray
    dem_source: str
    anchor_policy: str
    accuracy_ceiling_m: float = SRTM_VERTICAL_ACCURACY_M
    dem_is_surface_model: bool = False
    dem_datum: str = "EGM96 geoid (EPSG:5773)"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def height_map(self) -> np.ndarray:
        """The calibrated absolute surface, in metres above the DEM's datum."""
        return self.calibration.height_map

    @property
    def anchor_mask(self) -> np.ndarray:
        """Pixels used to fit, which must never be scored."""
        return self.calibration.anchor_mask

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description."""
        return {
            "tier": "C",
            "path": "srtm",
            "dem_source": self.dem_source,
            "anchor_policy": self.anchor_policy,
            "accuracy_ceiling_m": self.accuracy_ceiling_m,
            "dem_is_surface_model": self.dem_is_surface_model,
            "dem_datum": self.dem_datum,
            "accuracy_note": (
                f"The reference DEM's own vertical accuracy is about "
                f"{self.accuracy_ceiling_m:g} m. No height from this path is better "
                "than that, however small the anchor residual looks."
            ),
            "reference_model_note": (
                "The reference DEM is a surface model, so it includes buildings and "
                "vegetation like the depth map does. At a 30 m posting it still "
                "smooths an individual rooftop away, so the ground-versus-surface "
                "mismatch is reduced, not removed."
                if self.dem_is_surface_model else
                "The reference DEM is a bare-terrain model while the depth map "
                "describes the surface. They differ by exactly the quantity a "
                "surface model exists to report, which is why anchors are "
                "restricted to ground-like pixels."
            ),
            "datum_note": (
                f"Heights are absolute elevation above the DEM's datum "
                f"({self.dem_datum}), not height above local ground. This is a DSM, "
                "not an nDSM."
            ),
            **self.calibration.to_dict(),
            "diagnostics": self.diagnostics,
        }


def resample_to_grid(
    dem: DEMTile,
    crs: str,
    transform: tuple[float, float, float, float, float, float],
    shape: tuple[int, int],
) -> np.ndarray:
    """Reproject a DEM onto the image's exact pixel grid.

    Bilinear resampling: the DEM is far coarser than the image, so nearest
    neighbour would produce visible 30 m blocks in the fitted surface.

    Args:
        dem: The source DEM in geographic coordinates.
        crs: Target CRS, from the image.
        transform: Target affine transform, from the image.
        shape: Target ``(height, width)``.

    Returns:
        Float32 elevations on the image grid, ``NaN`` where the DEM had no data.

    Raises:
        CalibrationError: If reprojection fails.
    """
    try:
        from rasterio.transform import Affine
        from rasterio.warp import Resampling, reproject

        out = np.full(shape, np.nan, dtype=np.float32)
        reproject(
            source=dem.elevations,
            destination=out,
            src_transform=Affine(*dem.transform),
            src_crs="EPSG:4326",
            src_nodata=np.nan,
            dst_transform=Affine(*transform),
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        return out
    except Exception as exc:  # noqa: BLE001 - any failure is reported as one
        raise CalibrationError(
            f"Could not align the DEM with the image: {exc}",
            "Check that the image's CRS is one PROJ can handle.",
        ) from exc


def ground_like_mask(
    depth: np.ndarray, window: int = 64, percentile: float = 25.0
) -> np.ndarray:
    """Select pixels that look like ground rather than roof or canopy.

    A coarse morphological opening. Each ``window``-sized block contributes a
    low percentile of its own depth, and a pixel is kept when it sits at or
    below the **lowest such threshold among that block and its eight
    neighbours**.

    The neighbourhood step is what makes this work. Comparing a pixel only
    against its own block fails whenever a structure fills the block entirely:
    every pixel is then at or below the block's own percentile, and an entire
    rooftop is selected as ground. Widening to the surrounding blocks means a
    fully covered block is judged against the terrain beside it.

    This is the answer to the ground-versus-surface mismatch in the module
    docstring: SRTM samples terrain, so the anchors should too.

    Args:
        depth: Stage 1 relative depth.
        window: Block size in pixels. Should be comparable to the largest
            structure to be excluded; the neighbourhood step covers 3x this.
        percentile: Keep pixels at or below this percentile of the
            neighbourhood.

    Returns:
        Boolean mask of ground-like pixels.
    """
    height, width = depth.shape
    step = max(1, window)
    rows = (height + step - 1) // step
    cols = (width + step - 1) // step

    thresholds = np.full((rows, cols), np.inf, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            block = depth[r * step:(r + 1) * step, c * step:(c + 1) * step]
            finite = np.isfinite(block)
            if finite.any():
                thresholds[r, c] = float(np.percentile(block[finite], percentile))

    keep = np.zeros(depth.shape, dtype=bool)
    for r in range(rows):
        for c in range(cols):
            neighbourhood = thresholds[
                max(0, r - 1):r + 2, max(0, c - 1):c + 2
            ]
            usable = neighbourhood[np.isfinite(neighbourhood)]
            if usable.size == 0:
                continue
            limit = float(usable.min())
            block = depth[r * step:(r + 1) * step, c * step:(c + 1) * step]
            keep[r * step:(r + 1) * step, c * step:(c + 1) * step] = (
                np.isfinite(block) & (block <= limit)
            )
    return keep


@dataclass
class SRTMCalibrator:
    """Anchors relative depth against a coarse DEM to give absolute elevation.

    Attributes:
        source: Where the DEM comes from. Defaults to Copernicus GLO-30
            (2026-09-27); SRTM remains available as a documented fallback.
        n_anchors: Control points to fit with. Larger than the GCP default
            because DEM anchors are individually noisy even at GLO-30's 4 m.
        strategy: Anchor layout.
        fitter_name: Fitting method.
        prefer_ground: Restrict anchors to ground-like pixels. ``None`` (the
            default) derives it from the source: **on for a terrain DEM, off
            for a surface DEM**. Pass a bool to override. See
            :meth:`_ground_preference` for why this is not a constant.
        ground_window: Neighbourhood size for the ground filter, in pixels.
        seed: Base seed for reproducible anchor selection.
    """

    source: DEMSource | None = None
    n_anchors: int = 200
    strategy: AnchorStrategy = "stratified"
    fitter_name: str = "affine"
    prefer_ground: bool | None = None
    ground_window: int = 64
    seed: int = 0

    @staticmethod
    def _ground_preference(
        prefer_ground: bool | None, source: DEMSource
    ) -> tuple[bool, str]:
        """Decide whether to restrict anchors to ground-like pixels.

        The ground filter exists to answer one specific problem: a *terrain* DEM
        samples bare ground while Stage 1 depth describes the surface, so
        anchoring on rooftops compares unlike things. That reasoning does not
        transfer to a *surface* DEM, where the filter only discards good anchors.
        Measured on five georeferenced scenes (PROJECT_CONTEXT.md 4.8),
        restricting anchors lost 10 of 10 comparisons and flipped Madrid's
        beat-the-baseline verdict on its own, so a constant default was the
        wrong shape for this knob.

        Args:
            prefer_ground: Explicit override, or ``None`` to derive it.
            source: The DEM source, consulted for ``is_surface_model``.

        Returns:
            ``(prefer_ground, why)`` -- the decision and a recordable reason.
        """
        if prefer_ground is not None:
            return prefer_ground, "explicitly set by the caller"
        surface = bool(getattr(source, "is_surface_model", False))
        if surface:
            return False, (
                "derived: the DEM is a surface model, so its heights already "
                "include buildings and vegetation like the depth map does and "
                "restricting anchors to ground would only discard good ones"
            )
        return True, (
            "derived: the DEM is a bare-terrain model, so anchors are "
            "restricted to ground-like pixels to compare like with like"
        )

    def calibrate(
        self,
        relative_depth: np.ndarray,
        crs: str | None,
        transform: tuple[float, float, float, float, float, float] | None,
        stem: str = "",
    ) -> SRTMCalibration:
        """Calibrate a relative depth map to absolute elevation.

        Args:
            relative_depth: Stage 1 output, unitless.
            crs: CRS of the source raster. Required.
            transform: Affine geotransform of the source raster. Required.
            stem: Tile identifier, for messages and per-tile seeding.

        Returns:
            The :class:`SRTMCalibration`.

        Raises:
            NotGeoreferencedError: If the image has no CRS or transform. Without
                them there is no way to know which DEM tile overlaps it.
            CalibrationError: If the DEM cannot be fetched, aligned, or fitted.
        """
        if crs is None or transform is None:
            raise NotGeoreferencedError(
                f"{stem or 'This image'} has no CRS/transform, so no overlapping "
                "SRTM tile can be located. SRTM anchoring is impossible for "
                "non-georeferenced imagery, including every GAMUS tile.",
                "Use the GCP path (stage2_calibration.gcp) for relative-only "
                "imagery, or supply georeferenced input for this path.",
            )

        shape = (int(relative_depth.shape[0]), int(relative_depth.shape[1]))
        west, south, east, north = self._geographic_bounds(crs, transform, shape)
        source = self.source or CopernicusGLO30Source()
        dem = source.fetch(west, south, east, north)
        reference = resample_to_grid(dem, crs, transform, shape)

        valid = np.isfinite(reference) & np.isfinite(relative_depth)
        if not valid.any():
            raise CalibrationError(
                "The DEM and the image do not overlap, so no anchors could be "
                "placed.",
                "Check the image's CRS and extent.",
            )

        prefer_ground, ground_reason = self._ground_preference(
            self.prefer_ground, source)
        policy = f"any valid DEM pixel ({ground_reason})"
        eligible = valid
        if prefer_ground:
            ground = ground_like_mask(relative_depth, self.ground_window)
            candidate = valid & ground
            if int(candidate.sum()) >= self.n_anchors:
                eligible = candidate
                policy = (
                    f"ground-like pixels only (lowest quartile of depth within "
                    f"{self.ground_window} px windows), to match SRTM's terrain "
                    "sampling"
                )
            else:
                policy = (
                    "any valid DEM pixel (too few ground-like pixels for the "
                    "requested anchor count)"
                )

        available = int(eligible.sum())
        anchors = min(self.n_anchors, available)
        if anchors < 4:
            raise CalibrationError(
                f"Only {available} usable anchor pixel(s) after DEM alignment.",
                "The image may lie outside SRTM coverage, or be too small "
                "relative to the 30 m DEM posting.",
            )

        calibration = GCPCalibrator(
            n_anchors=anchors, strategy=self.strategy,
            fitter_name=self.fitter_name, seed=self.seed,
        ).calibrate(relative_depth, reference, eligible, stem or "srtm")

        dem_cells = self._dem_cell_estimate(transform, shape, dem)
        if dem_cells < 25:
            logger.warning(
                "%s spans only about %.0f SRTM cells. A 30 m DEM carries very "
                "little independent information over so small an area, and the "
                "fitted scale should be treated as weakly determined.",
                stem or "This image", dem_cells,
            )

        return SRTMCalibration(
            calibration=calibration,
            dem_reference=reference,
            dem_source=dem.source,
            anchor_policy=policy,
            accuracy_ceiling_m=float(
                getattr(source, "accuracy_ceiling_m", SRTM_VERTICAL_ACCURACY_M)
            ),
            dem_is_surface_model=bool(getattr(source, "is_surface_model", False)),
            dem_datum=str(getattr(source, "datum", "EGM96 geoid (EPSG:5773)")),
            diagnostics={
                "dem_cells_spanned": round(dem_cells, 1),
                "eligible_pixels": available,
                "anchors_used": anchors,
                "prefer_ground": prefer_ground,
                "prefer_ground_reason": ground_reason,
                "dem_range_m": [float(np.nanmin(reference)), float(np.nanmax(reference))],
                "weakly_determined": bool(dem_cells < 25),
                "bounds_wgs84": [west, south, east, north],
            },
        )

    @staticmethod
    def _geographic_bounds(
        crs: str, transform: tuple[float, ...], shape: tuple[int, int]
    ) -> tuple[float, float, float, float]:
        """Return the image's bounding box in WGS84 degrees.

        Args:
            crs: Image CRS.
            transform: Image affine transform.
            shape: ``(height, width)``.

        Returns:
            ``(west, south, east, north)`` in degrees.

        Raises:
            CalibrationError: If the bounds cannot be transformed.
        """
        try:
            from rasterio.transform import Affine, array_bounds
            from rasterio.warp import transform_bounds

            bounds = array_bounds(shape[0], shape[1], Affine(*transform))
            west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
            return float(west), float(south), float(east), float(north)
        except Exception as exc:  # noqa: BLE001
            raise CalibrationError(
                f"Could not work out where this image is on the globe: {exc}",
                "Check the image's CRS.",
            ) from exc

    @staticmethod
    def _dem_cell_estimate(
        transform: tuple[float, ...], shape: tuple[int, int], dem: DEMTile
    ) -> float:
        """Estimate how many DEM postings the image spans.

        A scene covering only a handful of 30 m cells cannot constrain a fit,
        and the caller is warned when that is the case.

        A DEM posting is not square on the ground. One arc-second of latitude
        is about 30.9 m everywhere, while one arc-second of longitude shrinks
        with the cosine of the latitude. Applying the longitude shrink to both
        axes overstates the count — by a third at 40 degrees — which both
        inflates a number shown to the user and weakens the "too small to
        constrain a fit" warning this feeds.

        Args:
            transform: Image affine transform.
            shape: ``(height, width)``.
            dem: The DEM, for its posting.

        Returns:
            Approximate number of DEM cells covered.
        """
        import math

        latitude = math.radians(dem.north)
        metres_per_degree_north = 110_574.0
        metres_per_degree_east = 111_320.0 * max(math.cos(latitude), 0.1)
        posting_north_m = dem.pixel_degrees_north_south * metres_per_degree_north
        posting_east_m = dem.pixel_degrees * metres_per_degree_east
        pixel_x_m = abs(float(transform[0]))
        pixel_y_m = abs(float(transform[4]))
        if min(posting_north_m, posting_east_m, pixel_x_m, pixel_y_m) <= 0:
            return 0.0
        return (
            (shape[1] * pixel_x_m / posting_east_m)
            * (shape[0] * pixel_y_m / posting_north_m)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the configuration."""
        source = self.source or CopernicusGLO30Source()
        prefer_ground, ground_reason = self._ground_preference(
            self.prefer_ground, source)
        return {
            "tier": "C", "path": "srtm",
            "dem_source": source.name,
            "dem_is_surface_model": bool(
                getattr(source, "is_surface_model", False)
            ),
            "n_anchors": self.n_anchors,
            "strategy": self.strategy,
            "fitter": self.fitter_name,
            "prefer_ground": prefer_ground,
            "prefer_ground_reason": ground_reason,
            "implemented": True,
            "accuracy_ceiling_m": float(
                getattr(source, "accuracy_ceiling_m", SRTM_VERTICAL_ACCURACY_M)
            ),
        }


#: The honest name for :class:`SRTMCalibrator`, which has been source-agnostic
#: since Copernicus GLO-30 was added. The old name is kept because the platform,
#: the tests and every recorded result refer to it; renaming it outright would
#: break the link between the code and the measurements in
#: ``docs/PROJECT_CONTEXT.md``.
DEMCalibrator = SRTMCalibrator
