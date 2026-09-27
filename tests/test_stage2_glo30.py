"""Tests for the Copernicus GLO-30 DEM source and the pluggable-source refactor.

Everything here is offline. Synthetic tiles are written into a cache directory
and the source is constructed with ``allow_network=False``, so the mosaic,
placement and guard logic is exercised without touching the network. The one
thing that genuinely needs the network -- downloading a real tile -- is asserted
only for its *failure* behaviour when offline.

The geometry these tests pin down is not hypothetical. Real GLO-30 tiles were
inspected before this was written: N46E007 is 3600x3600 at 1 arc-second and
starts at longitude 6.99986 rather than 7.0, and N52E004 is 2400x3600 because
GLO-30 coarsens its longitude posting above 50 degrees of latitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from stage2_calibration import (
    CalibrationError,
    CopernicusGLO30Source,
    SkadiSRTMSource,
    SRTMCalibrator,
)
from stage2_calibration.dem import DEMTile

#: One arc-second, GLO-30's posting below 50 degrees of latitude.
ARCSEC = 1.0 / 3600.0


def _write_tile(
    cache: Path, lat: int, lon: int, *, value: float,
    side_ew: int = 360, side_ns: int = 360,
    nodata: float | None = None,
) -> Path:
    """Write a synthetic GLO-30 tile into the cache, half-pixel offset like the real ones.

    The tile spans exactly one degree in each direction, as the real product
    does, so its posting follows from its pixel count. ``side_ew`` below
    ``side_ns`` reproduces GLO-30's longitude decimation above 50 degrees of
    latitude at 1/10 scale, which keeps the fixtures small.

    Args:
        cache: Cache directory to write into.
        lat: Integer latitude of the cell's southern edge.
        lon: Integer longitude of the cell's western edge.
        value: Constant elevation to fill the tile with.
        side_ew: Tile width in pixels, spanning one degree of longitude.
        side_ns: Tile height in pixels, spanning one degree of latitude.
        nodata: Optional nodata value to declare and to write in one corner.

    Returns:
        The path written.
    """
    name = CopernicusGLO30Source.tile_name(lat, lon)
    path = cache / f"{name}.tif"
    px_ew = 1.0 / side_ew
    px_ns = 1.0 / side_ns
    # The real product is pixel-centre referenced: the grid origin sits half a
    # pixel outside the whole degree.
    transform = Affine(px_ew, 0.0, lon - px_ew / 2.0,
                       0.0, -px_ns, (lat + 1) + px_ns / 2.0)
    band = np.full((side_ns, side_ew), value, dtype=np.float32)
    if nodata is not None:
        band[0, 0] = nodata
    profile = {
        "driver": "GTiff", "width": side_ew, "height": side_ns, "count": 1,
        "dtype": "float32", "crs": "EPSG:4326", "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(band, 1)
    return path


class TestTileNaming:
    """The product naming convention, which decides every URL and cache path."""

    def test_northern_eastern_hemisphere(self) -> None:
        """The label is the cell's south-west corner, zero padded."""
        assert (CopernicusGLO30Source.tile_name(46, 7)
                == "Copernicus_DSM_COG_10_N46_00_E007_00_DEM")

    def test_southern_western_hemisphere(self) -> None:
        """Negative degrees take S/W and their absolute value."""
        assert (CopernicusGLO30Source.tile_name(-50, -125)
                == "Copernicus_DSM_COG_10_S50_00_W125_00_DEM")

    def test_latitude_is_two_digits_and_longitude_three(self) -> None:
        """Padding is not cosmetic: the wrong width is a 404."""
        assert (CopernicusGLO30Source.tile_name(2, 8)
                == "Copernicus_DSM_COG_10_N02_00_E008_00_DEM")


class TestSourceProvenance:
    """What a number fitted against this DEM must be allowed to claim."""

    def test_accuracy_ceiling_is_the_documented_four_metres(self) -> None:
        """ESA's COP-DEM specification states <4 m absolute vertical at LE90."""
        assert CopernicusGLO30Source().accuracy_ceiling_m == 4.0

    def test_glo30_is_a_surface_model_and_srtm_is_not(self) -> None:
        """This is the structural difference, not just a smaller error bar."""
        assert CopernicusGLO30Source().is_surface_model is True
        assert SkadiSRTMSource().is_surface_model is False

    def test_the_two_sources_do_not_share_a_datum(self) -> None:
        """Calibrated heights inherit it, so it must travel with the number."""
        assert "EGM2008" in CopernicusGLO30Source().datum
        assert "EGM96" in SkadiSRTMSource().datum

    def test_source_is_named_for_provenance(self) -> None:
        """The DEM behind a number must be recorded, including that it is a DSM."""
        name = CopernicusGLO30Source().name
        assert "GLO-30" in name
        assert "DSM" in name

    def test_caches_separately_from_srtm(self) -> None:
        """Two DEMs of the same ground in one directory is a provenance trap."""
        glo = CopernicusGLO30Source()._tile_path(46, 7)[1]
        srtm = SkadiSRTMSource()._tile_path(46, 7)[1]
        assert glo.parent != srtm.parent


class TestOfflineBehaviour:
    """A demo without network must fail loudly, not hang or invent data."""

    def test_missing_tile_without_network_is_a_clear_error(
        self, tmp_path: Path
    ) -> None:
        """Offline with an empty cache names the problem and the remedy."""
        source = CopernicusGLO30Source(cache_dir=tmp_path, allow_network=False)
        with pytest.raises(CalibrationError) as excinfo:
            source.fetch(7.5, 45.9, 7.7, 46.05)
        assert "not cached" in str(excinfo.value)
        assert "local DEM" in (excinfo.value.remedy or "")

    def test_a_cached_tile_needs_no_network(self, tmp_path: Path) -> None:
        """The whole point of the cache: a second run is offline-capable."""
        _write_tile(tmp_path, 46, 7, value=1500.0)
        source = CopernicusGLO30Source(cache_dir=tmp_path, allow_network=False)
        dem = source.fetch(7.2, 46.2, 7.4, 46.4)
        assert np.nanmin(dem.elevations) == pytest.approx(1500.0)


class TestMosaic:
    """Stitching 1-degree cells onto one uniform grid."""

    def test_reads_the_tiles_own_transform_not_the_whole_degree(
        self, tmp_path: Path
    ) -> None:
        """Real tiles are half-pixel offset; synthesising the origin misaligns them.

        A half-pixel error is 15 m on the ground, which is silent: the reference
        still looks like a plausible DEM, it is just in the wrong place.
        """
        _write_tile(tmp_path, 46, 7, value=1500.0)
        dem = CopernicusGLO30Source(
            cache_dir=tmp_path, allow_network=False
        ).fetch(7.2, 46.2, 7.4, 46.4)
        assert dem.west == pytest.approx(7.0 - (1.0 / 360) / 2.0)
        assert dem.west != pytest.approx(7.0)

    def test_four_cells_mosaic_at_whole_pixel_offsets(self, tmp_path: Path) -> None:
        """Each cell lands in its own quadrant with no gap and no overlap."""
        for lat, lon, value in ((46, 7, 10.0), (46, 8, 20.0),
                                (45, 7, 30.0), (45, 8, 40.0)):
            _write_tile(tmp_path, lat, lon, value=value)
        dem = CopernicusGLO30Source(
            cache_dir=tmp_path, allow_network=False
        ).fetch(7.5, 45.5, 8.5, 46.5)
        assert dem.elevations.shape == (720, 720)
        # Quadrants, north-west first, matching the values written above.
        assert dem.elevations[100, 100] == pytest.approx(10.0)
        assert dem.elevations[100, 500] == pytest.approx(20.0)
        assert dem.elevations[500, 100] == pytest.approx(30.0)
        assert dem.elevations[500, 500] == pytest.approx(40.0)
        assert not np.isnan(dem.elevations).any()

    def test_a_cell_absent_from_the_public_instance_leaves_nan(
        self, tmp_path: Path
    ) -> None:
        """An absent tile must read as absent, never as sea level.

        A 404 is ordinary here -- ocean-only cells are not published, and a few
        tiles over specific countries are withheld from the public instance. If
        those became 0.0 they would be fitted against as if they were real
        elevations, which is the same trap as GAMUS's -5.0 fill.
        """
        for lat, lon, value in ((46, 7, 10.0), (46, 8, 20.0), (45, 7, 30.0)):
            _write_tile(tmp_path, lat, lon, value=value)

        class OneCellWithheld(CopernicusGLO30Source):
            """Reports the south-east cell as not published, as a 404 would."""

            def _load_cell(
                self, lat: int, lon: int
            ) -> tuple[np.ndarray, float, float, float, float] | None:
                """Return ``None`` for the withheld cell, else defer to the base."""
                if (lat, lon) == (45, 8):
                    return None
                return super()._load_cell(lat, lon)

        dem = OneCellWithheld(
            cache_dir=tmp_path, allow_network=False
        ).fetch(7.5, 45.5, 8.5, 46.5)
        assert dem.elevations.shape == (720, 720)
        assert dem.elevations[100, 100] == pytest.approx(10.0)
        assert np.isnan(dem.elevations[500, 500])
        assert (dem.elevations == 0.0).sum() == 0

    def test_declared_nodata_becomes_nan(self, tmp_path: Path) -> None:
        """A void must not be fitted against as if it were an elevation."""
        _write_tile(tmp_path, 46, 7, value=1500.0, nodata=-32767.0)
        dem = CopernicusGLO30Source(
            cache_dir=tmp_path, allow_network=False
        ).fetch(7.2, 46.2, 7.4, 46.4)
        assert np.isnan(dem.elevations[0, 0])
        assert np.isfinite(dem.elevations[1, 1])

    def test_no_coverage_at_all_is_a_named_failure(self, tmp_path: Path) -> None:
        """Ocean and withheld tiles are ordinary, so the message must say so."""
        source = CopernicusGLO30Source(cache_dir=tmp_path, allow_network=False)
        with pytest.raises(CalibrationError):
            source.fetch(-30.0, -30.0, -29.9, -29.9)


class TestLatitudeBandGuard:
    """GLO-30 changes its longitude posting above 50 degrees of latitude."""

    def test_mixed_postings_are_refused_rather_than_stretched(
        self, tmp_path: Path
    ) -> None:
        """Mosaicking across the boundary would be a silent wrong answer.

        Verified against the real product: N46E007 is 3600 columns at 1
        arc-second, N52E004 is 2400 at 1.5. Forcing both onto one uniform grid
        would stretch one of them sideways by 50% and misalign every anchor
        drawn from it, which is worse than refusing.
        """
        _write_tile(tmp_path, 49, 7, value=100.0, side_ew=360)
        _write_tile(tmp_path, 50, 7, value=200.0, side_ew=240)
        source = CopernicusGLO30Source(cache_dir=tmp_path, allow_network=False)
        with pytest.raises(CalibrationError) as excinfo:
            source.fetch(7.2, 49.5, 7.4, 50.5)
        assert "latitude band" in str(excinfo.value)
        assert "50 degrees" in (excinfo.value.remedy or "")


class TestNonSquarePostings:
    """A DEM grid that is not square in degrees must survive to the calibrator."""

    def test_dem_tile_transform_uses_both_postings(self) -> None:
        """The affine's y scale must come from the north-south posting."""
        tile = DEMTile(
            elevations=np.zeros((10, 10), np.float32), west=4.0, north=53.0,
            pixel_degrees=ARCSEC * 1.5, source="test",
            pixel_degrees_ns=ARCSEC,
        )
        a, _, c, _, e, f = tile.transform
        assert a == pytest.approx(ARCSEC * 1.5)
        assert e == pytest.approx(-ARCSEC)
        assert (c, f) == (4.0, 53.0)

    def test_a_square_grid_still_works_unchanged(self) -> None:
        """Omitting the second posting must behave exactly as before."""
        tile = DEMTile(
            elevations=np.zeros((10, 10), np.float32), west=7.0, north=47.0,
            pixel_degrees=ARCSEC, source="test",
        )
        assert tile.pixel_degrees_north_south == pytest.approx(ARCSEC)
        assert tile.transform[4] == pytest.approx(-ARCSEC)

    def test_cell_estimate_uses_the_north_south_posting_for_latitude(self) -> None:
        """Using the coarsened longitude posting for both axes overstates coverage.

        A 25 km scene at 52N spans the same number of rows whatever the
        longitude decimation does, so the estimate must not inflate with it.
        """
        transform = (10.0, 0.0, 0.0, 0.0, -10.0, 0.0)
        square = DEMTile(
            elevations=np.zeros((3, 3), np.float32), west=0.0, north=52.0,
            pixel_degrees=ARCSEC, source="test")
        decimated = DEMTile(
            elevations=np.zeros((3, 3), np.float32), west=0.0, north=52.0,
            pixel_degrees=ARCSEC * 1.5, source="test", pixel_degrees_ns=ARCSEC)
        rows_square = SRTMCalibrator._dem_cell_estimate(transform, (2500, 2500), square)
        rows_dec = SRTMCalibrator._dem_cell_estimate(transform, (2500, 2500), decimated)
        # Only the east-west axis coarsens, so the count falls by 1.5x, not 2.25x.
        assert rows_square / rows_dec == pytest.approx(1.5, rel=0.01)


class TestCeilingFlowsFromTheSource:
    """The accuracy ceiling must follow the DEM, not a module constant."""

    class _Ramp:
        """A synthetic DEM source declaring GLO-30's properties."""

        name = "synthetic GLO-30 stand-in"
        accuracy_ceiling_m = 4.0
        is_surface_model = True
        datum = "EGM2008 geoid (EPSG:3855)"

        def fetch(self, west: float, south: float, east: float,
                  north: float) -> DEMTile:
            """Return a north-to-south ramp covering the requested bounds."""
            side = 128
            pad = 0.05
            column = np.linspace(3000.0, 1000.0, side, dtype=np.float32)[:, None]
            return DEMTile(
                elevations=np.repeat(column, side, axis=1),
                west=west - pad, north=north + pad,
                pixel_degrees=((east - west) + 2 * pad) / side,
                source=self.name,
            )

    @staticmethod
    def _calibrate(source: object) -> object:
        """Run the calibrator over a synthetic depth field with the given source."""
        size = 256
        depth = np.repeat(
            np.linspace(40.0, 180.0, size, dtype=np.float32)[:, None], size, axis=1)
        return SRTMCalibrator(source=source, n_anchors=80).calibrate(
            depth, "EPSG:32632", (10.0, 0.0, 390000.0, 0.0, -10.0, 5100000.0), "t")

    def test_a_four_metre_source_reports_four_metres(self) -> None:
        """Not 16: that would be SRTM's ceiling stapled onto another DEM."""
        result = self._calibrate(self._Ramp())
        assert result.accuracy_ceiling_m == 4.0
        assert "4 m" in result.to_dict()["accuracy_note"]

    def test_the_surface_model_caveat_replaces_the_terrain_one(self) -> None:
        """A DSM reference must not be described as sampling bare ground."""
        payload = self._calibrate(self._Ramp()).to_dict()
        assert payload["dem_is_surface_model"] is True
        assert "surface model" in payload["reference_model_note"]
        assert "EGM2008" in payload["datum_note"]

    def test_the_datum_is_not_silently_egm96(self) -> None:
        """SRTM's datum must not travel with a Copernicus-anchored height."""
        payload = self._calibrate(self._Ramp()).to_dict()
        assert "EGM96" not in payload["datum_note"]

    def test_configuration_reports_the_wired_source(self) -> None:
        """A recorded config must identify which DEM actually ran."""
        payload = SRTMCalibrator(source=self._Ramp()).to_dict()
        assert payload["accuracy_ceiling_m"] == 4.0
        assert payload["dem_is_surface_model"] is True

    def test_glo30_is_the_default_source(self) -> None:
        """Flipped 2026-09-27: nothing measured favours SRTM as the default."""
        payload = SRTMCalibrator().to_dict()
        assert payload["accuracy_ceiling_m"] == 4.0
        assert payload["dem_is_surface_model"] is True
        assert "GLO-30" in payload["dem_source"]

    def test_srtm_survives_as_an_explicit_fallback(self) -> None:
        """The fallback must stay reachable and keep its own, worse, ceiling."""
        payload = SRTMCalibrator(source=SkadiSRTMSource()).to_dict()
        assert payload["accuracy_ceiling_m"] == 16.0
        assert payload["dem_is_surface_model"] is False


class TestReferenceHeightsAreNotGatedByCRS:
    """The Part 0 correction, pinned so the docs cannot drift from it again.

    ``docs/PROJECT_CONTEXT.md`` described a single "has CRS" gate until
    2026-09-27, which contradicted its own section 4.2: every metre-valued GAMUS
    number came from tiles that carry no georeferencing at all. The real rule is
    reference heights first, CRS second. These tests assert the property rather
    than the prose.
    """

    @staticmethod
    def _tile(size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (relative depth, truth height in metres, eligible mask)."""
        ramp = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
        depth = np.repeat(ramp, size, axis=1) * 100.0
        truth = depth * 0.5 + 20.0
        return depth, truth, np.ones((size, size), dtype=bool)

    def test_gcp_anchoring_needs_no_crs_and_returns_metres(self) -> None:
        """The GCP calibrator takes no CRS argument and cannot consult one."""
        from stage2_calibration import GCPCalibrator

        depth, truth, eligible = self._tile()
        result = GCPCalibrator(n_anchors=25).calibrate(depth, truth, eligible, "gamus")
        # A faithful affine recovery of truth = 0.5*depth + 20.
        assert result.height_map.shape == depth.shape
        assert np.allclose(result.height_map, truth, atol=1e-3)
        assert result.fallback_reason is None

    def test_only_the_dem_path_raises_not_georeferenced(self) -> None:
        """The CRS requirement belongs to the DEM route alone."""
        from stage2_calibration import GCPCalibrator, NotGeoreferencedError

        depth, truth, eligible = self._tile()
        # The GCP path completes on exactly the input the DEM path refuses.
        GCPCalibrator(n_anchors=25).calibrate(depth, truth, eligible, "no-crs")
        with pytest.raises(NotGeoreferencedError):
            SRTMCalibrator().calibrate(depth, None, None, "no-crs")

    def test_gcp_calibrate_accepts_no_georeferencing_arguments_at_all(self) -> None:
        """A signature check: there is no CRS parameter to pass, gated or not."""
        import inspect

        from stage2_calibration import GCPCalibrator

        names = set(inspect.signature(GCPCalibrator.calibrate).parameters)
        assert names == {"self", "relative_depth", "truth_height", "eligible", "stem"}
        assert not names & {"crs", "transform", "georeferencing", "is_georeferenced"}
