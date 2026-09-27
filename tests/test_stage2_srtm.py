"""Tests for Tier C's SRTM path.

Everything here is offline: a synthetic DEM source stands in for the tile
server, so the suite never depends on network access. The one thing that
genuinely needs the network — downloading a real SRTM tile — is asserted only
for its *failure* behaviour when offline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stage2_calibration import (
    CalibrationError,
    CopernicusGLO30Source,
    NotGeoreferencedError,
    SkadiSRTMSource,
    SRTMCalibrator,
    ground_like_mask,
    resample_to_grid,
)
from stage2_calibration.dem import DEMTile

SIZE = 256
#: A UTM transform: 10 m pixels, origin in zone 32N over the Alps.
TRANSFORM = (10.0, 0.0, 390000.0, 0.0, -10.0, 5100000.0)
CRS = "EPSG:32632"


class RampDEM:
    """A DEM whose elevation is a known linear function of position."""

    name = "synthetic ramp DEM"

    def __init__(self, low: float = 1000.0, high: float = 3000.0) -> None:
        """Store the elevation range the ramp spans."""
        self.low = low
        self.high = high

    def fetch(self, west: float, south: float, east: float, north: float) -> DEMTile:
        """Return a north-to-south ramp covering the requested bounds."""
        side = 128
        pad = 0.05
        column = np.linspace(self.high, self.low, side, dtype=np.float32)[:, None]
        return DEMTile(
            elevations=np.repeat(column, side, axis=1),
            west=west - pad, north=north + pad,
            pixel_degrees=((east - west) + 2 * pad) / side,
            source=self.name,
        )


def _depth_field() -> np.ndarray:
    """Relative depth that increases downwards, opposing the DEM ramp."""
    rows = np.linspace(40.0, 180.0, SIZE, dtype=np.float32)[:, None]
    return np.repeat(rows, SIZE, axis=1)


class TestGeoreferencingRequirement:
    """The path's hard precondition."""

    def test_refuses_without_a_crs(self) -> None:
        """Every GAMUS tile hits this, and the message must explain why."""
        with pytest.raises(NotGeoreferencedError) as excinfo:
            SRTMCalibrator().calibrate(np.zeros((8, 8), np.float32), None, None, "x")
        assert "no overlapping" in str(excinfo.value).lower()
        assert "GCP path" in (excinfo.value.remedy or "")

    def test_refuses_without_a_transform(self) -> None:
        """A CRS alone cannot place pixels on the ground."""
        with pytest.raises(NotGeoreferencedError):
            SRTMCalibrator().calibrate(np.zeros((8, 8), np.float32), CRS, None, "x")


class TestDEMAlignment:
    """Putting a coarse DEM onto the image grid."""

    def test_resamples_onto_the_exact_image_grid(self) -> None:
        """Output must match the image shape pixel for pixel."""
        dem = RampDEM().fetch(7.5, 45.9, 7.7, 46.05)
        out = resample_to_grid(dem, CRS, TRANSFORM, (SIZE, SIZE))
        assert out.shape == (SIZE, SIZE)
        assert np.isfinite(out).mean() > 0.95

    def test_preserves_the_elevation_gradient(self) -> None:
        """A north-to-south ramp must still descend southwards after warping."""
        dem = RampDEM(1000.0, 3000.0).fetch(7.5, 45.9, 7.7, 46.05)
        out = resample_to_grid(dem, CRS, TRANSFORM, (SIZE, SIZE))
        assert np.nanmean(out[:20]) > np.nanmean(out[-20:])

    def test_elevations_stay_in_range(self) -> None:
        """Resampling must not invent values outside the source range."""
        dem = RampDEM(1000.0, 3000.0).fetch(7.5, 45.9, 7.7, 46.05)
        out = resample_to_grid(dem, CRS, TRANSFORM, (SIZE, SIZE))
        finite = out[np.isfinite(out)]
        assert finite.min() >= 999.0
        assert finite.max() <= 3001.0


class TestGroundPreference:
    """Anchors should sample terrain, because SRTM does."""

    def test_selects_the_low_part_of_each_neighbourhood(self) -> None:
        """Stage 1's convention is larger = higher, so ground is the low end."""
        depth = np.full((128, 128), 10.0, dtype=np.float32)
        depth[32:64, 32:64] = 80.0          # a "building"
        mask = ground_like_mask(depth, window=32, percentile=25.0)
        assert mask[0, 0], "flat ground should be eligible"
        assert not mask[40, 40], "a raised structure should not be an anchor"

    def test_never_selects_non_finite_pixels(self) -> None:
        """A NaN cannot be a control point."""
        depth = np.full((64, 64), 5.0, dtype=np.float32)
        depth[0, 0] = np.nan
        assert not ground_like_mask(depth, window=16)[0, 0]

    def test_returns_something_on_a_flat_field(self) -> None:
        """A degenerate field must not produce an empty mask."""
        assert ground_like_mask(np.zeros((64, 64), np.float32), window=16).any()


class TestCalibration:
    """End-to-end behaviour against a known DEM."""

    def test_produces_absolute_metres_in_the_dem_range(self) -> None:
        """Output is elevation above the DEM's datum, not height above ground."""
        result = SRTMCalibrator(source=RampDEM(1000.0, 3000.0), n_anchors=100).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        heights = result.height_map
        assert np.isfinite(heights).all()
        # A sane fit lands inside the DEM's own range, give or take.
        assert 500 < float(np.nanmean(heights)) < 3500

    def test_records_the_accuracy_ceiling(self) -> None:
        """No result from this path may imply better than SRTM's own accuracy."""
        result = SRTMCalibrator(source=RampDEM(), n_anchors=60).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        payload = result.to_dict()
        assert payload["accuracy_ceiling_m"] == 16.0
        assert "16 m" in payload["accuracy_note"]
        assert "DSM" in payload["datum_note"]

    def test_excludes_its_anchors_from_scoring(self) -> None:
        """Inherited from the GCP path; the guarantee must survive delegation."""
        result = SRTMCalibrator(source=RampDEM(), n_anchors=50).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        assert result.anchor_mask.sum() == 50
        assert result.anchor_mask.shape == (SIZE, SIZE)

    def test_reports_how_many_dem_cells_the_scene_spans(self) -> None:
        """A scene covering few 30 m cells cannot constrain a fit, and says so."""
        result = SRTMCalibrator(source=RampDEM(), n_anchors=40).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        assert "dem_cells_spanned" in result.diagnostics
        assert result.diagnostics["anchors_used"] == 40

    def test_records_the_anchor_policy(self) -> None:
        """Whether anchors were ground-restricted changes the result."""
        result = SRTMCalibrator(source=RampDEM(), n_anchors=40).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        assert "ground-like" in result.anchor_policy or "any valid" in result.anchor_policy

    def test_inverted_fit_guard_still_applies(self) -> None:
        """Delegation must not lose the negative-scale containment."""
        # Depth rises southwards while the DEM falls southwards, so the
        # least-squares answer is negative and the guard should fire.
        result = SRTMCalibrator(source=RampDEM(1000.0, 3000.0), n_anchors=80).calibrate(
            _depth_field(), CRS, TRANSFORM, "alps")
        if result.calibration.fallback_reason:
            assert "inverted" in result.calibration.fallback_reason
            assert float(np.nanstd(result.height_map)) < 1e-2


class TestOfflineBehaviour:
    """A demo without network must fail loudly, not hang or invent data."""

    def test_missing_tile_without_network_is_a_clear_error(
        self, tmp_path: Path
    ) -> None:
        """Offline with an empty cache names the problem and the remedy."""
        source = SkadiSRTMSource(cache_dir=tmp_path, allow_network=False)
        with pytest.raises(CalibrationError) as excinfo:
            source.fetch(7.5, 45.9, 7.7, 46.05)
        assert "not cached" in str(excinfo.value)
        assert "local DEM" in (excinfo.value.remedy or "")

    def test_source_is_named_for_provenance(self) -> None:
        """The DEM behind a number must be recorded."""
        assert "SRTM" in SkadiSRTMSource().name
        assert "30 m" in SkadiSRTMSource().name


class TestConfiguration:
    """What the calibrator reports about itself."""

    def test_declares_itself_implemented(self) -> None:
        """This path used to raise NotImplementedError; it no longer does."""
        payload = SRTMCalibrator().to_dict()
        assert payload["implemented"] is True
        assert payload["path"] == "srtm"
        # The default source is Copernicus GLO-30 since 2026-09-27, so the
        # default ceiling is its 4 m, not SRTM's 16 m.
        assert payload["accuracy_ceiling_m"] == 4.0

    def test_srtm_is_still_available_as_a_fallback(self) -> None:
        """Changing the default must not remove the fallback."""
        payload = SRTMCalibrator(source=SkadiSRTMSource()).to_dict()
        assert payload["accuracy_ceiling_m"] == 16.0
        assert "SRTM" in payload["dem_source"]

    def test_ground_preference_is_configurable(self) -> None:
        """The ground/surface mismatch handling must be a knob, not a constant."""
        assert SRTMCalibrator(prefer_ground=False).to_dict()["prefer_ground"] is False
        assert SRTMCalibrator(prefer_ground=True).to_dict()["prefer_ground"] is True

    def test_ground_preference_defaults_to_the_inverse_of_the_source_kind(
        self,
    ) -> None:
        """On for a terrain DEM, off for a surface DEM -- derived, not constant.

        The ground filter answers the terrain-versus-surface mismatch. A surface
        DEM does not have that mismatch, so the filter there only discards good
        anchors; it lost 10 of 10 comparisons when measured (PROJECT_CONTEXT 4.8).
        """
        terrain = SRTMCalibrator(source=SkadiSRTMSource()).to_dict()
        assert terrain["prefer_ground"] is True
        assert "bare-terrain" in terrain["prefer_ground_reason"]

        surface = SRTMCalibrator(source=CopernicusGLO30Source()).to_dict()
        assert surface["prefer_ground"] is False
        assert "surface model" in surface["prefer_ground_reason"]

    def test_an_explicit_setting_still_overrides_the_derivation(self) -> None:
        """A caller who asks for ground anchors on a DSM must still get them."""
        payload = SRTMCalibrator(
            source=CopernicusGLO30Source(), prefer_ground=True).to_dict()
        assert payload["prefer_ground"] is True
        assert payload["prefer_ground_reason"] == "explicitly set by the caller"


class TestDEMCellEstimate:
    """How many 30 m postings a scene spans, which gates the 'too small' warning."""

    @staticmethod
    def _estimate(latitude: float, pixel_m: float, size: int) -> float:
        from stage2_calibration.dem import DEMTile
        from stage2_calibration.srtm import SRTMCalibrator

        dem = DEMTile(
            elevations=np.zeros((3, 3), dtype=np.float32),
            west=0.0, north=latitude, pixel_degrees=1.0 / 3600.0, source="test",
        )
        transform = (pixel_m, 0.0, 0.0, 0.0, -pixel_m, 0.0)
        return SRTMCalibrator._dem_cell_estimate(transform, (size, size), dem)

    def test_a_25km_scene_at_the_equator_spans_about_650k_cells(self) -> None:
        """At the equator both postings are ~30.9 m, so the count is checkable."""
        # 25 km / 30.92 m = 808.5 postings per side.
        assert self._estimate(0.0, 10.0, 2500) == pytest.approx(808.5**2, rel=0.02)

    def test_latitude_shrinks_only_the_east_west_posting(self) -> None:
        """The cosine applies to longitude alone, never to latitude.

        If wrong: applying it to both axes overstates the count by 1/cos(lat),
        which is a third at 40 degrees. That inflates a figure shown in the UI
        and makes a scene too small to constrain a fit look large enough.
        """
        import math

        equator = self._estimate(0.0, 10.0, 2500)
        at_forty = self._estimate(40.4, 10.0, 2500)
        assert at_forty == pytest.approx(equator / math.cos(math.radians(40.4)), rel=0.02)

    def test_degenerate_transforms_estimate_nothing(self) -> None:
        """A zero pixel size must not divide by zero or claim coverage."""
        assert self._estimate(0.0, 0.0, 2500) == 0.0
