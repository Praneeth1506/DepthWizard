"""Tests for the viewer's cosmetic sun position.

Nothing here is an accuracy test, because nothing this module produces is a
measurement. What is worth pinning is that it stays *inside* its lane: it
produces a plausible angle where coordinates exist, produces nothing where they
do not, and never raises in a way that could stop a scene being written.
"""

from __future__ import annotations

import datetime as _dt

import pytest

from webapp.sun import (
    GOLDEN_ELEVATION_DEG,
    centre_latlon,
    lighting_for_scene,
    scene_lighting,
    solar_position,
)

#: Zermatt, the scene this was tuned against.
ALPS = (45.99, 7.66)


class TestSolarPosition:
    """The library call itself, sanity-checked against known geometry."""

    def test_noon_sun_is_south_in_the_northern_hemisphere(self) -> None:
        """A northern-hemisphere summer noon puts the sun near due south."""
        # 12:00 UTC is close to solar noon at ~7.7E (about 31 minutes early).
        when = _dt.datetime(2026, 6, 21, 11, 30, tzinfo=_dt.timezone.utc)
        azimuth, elevation = solar_position(*ALPS, when)
        assert 150 < azimuth < 210
        assert elevation > 60

    def test_midnight_sun_is_below_the_horizon(self) -> None:
        """Negative elevation is the signal the viewer refuses to light from."""
        when = _dt.datetime(2026, 6, 21, 0, 0, tzinfo=_dt.timezone.utc)
        _, elevation = solar_position(*ALPS, when)
        assert elevation < 0


class TestSceneLighting:
    """The payload written into scene.json."""

    def test_no_coordinates_yields_no_payload(self) -> None:
        """A GAMUS tile has no sun position, and must not be given a fake one."""
        assert scene_lighting(None, None) is None
        assert scene_lighting(45.0, None) is None

    def test_elevation_lands_near_golden_hour(self) -> None:
        """The whole point is a raking light, not an overhead one."""
        payload = scene_lighting(*ALPS)
        assert payload is not None
        assert abs(payload["sun_elevation_deg"] - GOLDEN_ELEVATION_DEG) < 6

    def test_sun_is_in_the_east(self) -> None:
        """Morning, not evening.

        The viewer opens looking north-west, so a western sun would open every
        scene backlit. See the module docstring.
        """
        payload = scene_lighting(*ALPS)
        assert payload is not None
        assert 0 < payload["sun_azimuth_deg"] < 180

    def test_payload_declares_itself_cosmetic(self) -> None:
        """A real sun angle must not read as a claim about accuracy."""
        payload = scene_lighting(*ALPS)
        assert payload is not None
        assert payload["cosmetic"] is True
        assert "cosmetic" in payload["note"] or "rendering choice" in payload["note"]
        assert "accurate" in payload["note"]

    def test_records_its_own_provenance(self) -> None:
        """Which library, which instant, which place -- all recoverable."""
        payload = scene_lighting(*ALPS)
        assert payload is not None
        assert payload["library"].startswith("astral")
        assert payload["latitude"] == pytest.approx(ALPS[0], abs=1e-6)
        _dt.datetime.fromisoformat(payload["instant_utc"])

    @pytest.mark.parametrize("latitude", [-89.0, -45.0, 0.0, 45.0, 89.0])
    def test_every_latitude_is_lit_somehow(self, latitude: float) -> None:
        """Including polar ones, where golden hour may never occur.

        A scene that could not be lit would render black, which is worse than a
        sun in an odd place. The fallback is the day's highest elevation.
        """
        payload = scene_lighting(latitude, 0.0)
        assert payload is not None
        assert 0.0 <= payload["sun_azimuth_deg"] <= 360.0


class TestCentreLatLon:
    """Recovering a scene's centre from what scene.json already records."""

    #: Zermatt's recorded georeferencing.
    GEO = {
        "crs": "EPSG:32632",
        "transform": [10.0, 0.0, 383690.0, 0.0, -10.0, 5106300.0],
    }

    def test_recovers_the_scene_centre(self) -> None:
        """A UTM transform must come back as the right place on the globe."""
        located = centre_latlon(self.GEO, 2500, 2500)
        assert located is not None
        latitude, longitude = located
        assert latitude == pytest.approx(45.99, abs=0.05)
        assert longitude == pytest.approx(7.66, abs=0.05)

    @pytest.mark.parametrize("georeferencing", [
        None, {}, {"crs": "EPSG:32632"}, {"transform": [1, 0, 0, 0, -1, 0]},
        {"crs": "EPSG:32632", "transform": [1, 2]},
    ])
    def test_incomplete_georeferencing_yields_nothing(
        self, georeferencing: dict | None
    ) -> None:
        """Absence is the normal answer, not an error."""
        assert centre_latlon(georeferencing, 100, 100) is None

    def test_an_unreadable_crs_does_not_raise(self) -> None:
        """Lighting must never be the reason a scene fails to export."""
        broken = {"crs": "EPSG:NOT-A-CRS", "transform": [10.0, 0, 0, 0, -10.0, 0]}
        assert centre_latlon(broken, 100, 100) is None

    def test_lighting_for_scene_joins_the_two_halves(self) -> None:
        """The one call a scene writer makes."""
        payload = lighting_for_scene(self.GEO, 2500, 2500)
        assert payload is not None
        assert payload["cosmetic"] is True
        assert lighting_for_scene(None, 2500, 2500) is None
