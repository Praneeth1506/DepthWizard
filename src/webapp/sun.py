"""Sun position for a scene's lighting, which is cosmetic only.

Nothing in this module feeds a reported number. It exists so a georeferenced
scene can be lit from where the sun actually was over that ground, which makes
terrain read as terrain instead of as a flat shaded sheet. The solar geometry
comes from ``astral``; it is not hand-derived, because getting declination and
the equation of time right by hand is exactly the kind of thing that looks
correct and is quietly off by degrees.

**The honesty boundary, stated once.** A real sun angle makes the picture
plausible, not measured. The shadows are cast by a depth-derived surface whose
own accuracy is the subject of ``docs/PROJECT_CONTEXT.md`` sections 4.8 and 4.9;
dressing it in correct astronomy does not improve it. Every payload this module
produces therefore carries ``"cosmetic": True`` and a ``note`` saying so, and no
caller may present shadow direction as evidence of anything.

Scenes with no georeferencing (every GAMUS tile) get no payload at all. The
viewer falls back to a fixed, pleasing angle for those and says nothing about
where the sun was, because there is no answer to give.
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Any

__all__ = [
    "GOLDEN_ELEVATION_DEG",
    "solar_position",
    "scene_lighting",
    "centre_latlon",
    "lighting_for_scene",
]

logger = logging.getLogger("webapp.sun")

#: The elevation we aim for, in degrees. Golden hour rather than noon: a sun
#: overhead casts shadows straight down, which reveals nothing about relief.
#:
#: 25 rather than the 15 first tried. 15 degrees is textbook golden hour and it
#: looks right on a city tile, but on a 25 km alpine scene a 15 degree sun
#: throws kilometre-long shadows that put whole valleys into darkness -- tested
#: on Zermatt, where the entire foreground went black. 25 degrees still rakes
#: the relief and still reads as morning; it just does not swallow the scene.
GOLDEN_ELEVATION_DEG: float = 25.0

#: Acceptable band around the target before we fall back to the day's best.
_ELEVATION_BAND = (12.0, 38.0)

#: Northern-summer date. Chosen so high-latitude scenes (Zermatt at 46N is the
#: highest on hand) actually reach the target elevation in the evening; in
#: midwinter they may not clear it at all, and the fallback below would trigger
#: for cosmetic rather than astronomical reasons.
_REFERENCE_DATE = _dt.date(2026, 6, 21)

#: Sampling step when scanning the day, in minutes. One minute is needlessly
#: fine for a lighting angle and 15 is coarse enough to miss the band at high
#: latitudes where the sun tracks slowly.
_STEP_MINUTES = 5


def solar_position(
    latitude: float, longitude: float, when: _dt.datetime
) -> tuple[float, float]:
    """Return the sun's ``(azimuth, elevation)`` in degrees at a place and time.

    Args:
        latitude: Degrees north, positive.
        longitude: Degrees east, positive.
        when: A timezone-aware instant.

    Returns:
        ``(azimuth_deg, elevation_deg)``. Azimuth is measured clockwise from
        north, elevation above the horizon; negative elevation means below it.

    Raises:
        ImportError: If ``astral`` is not installed.
    """
    from astral import Observer
    from astral.sun import azimuth, elevation

    observer = Observer(latitude=latitude, longitude=longitude)
    return float(azimuth(observer, when)), float(elevation(observer, when))


def _golden_hour(latitude: float, longitude: float) -> tuple[_dt.datetime, float, float]:
    """Find a morning instant whose sun elevation is close to golden hour.

    Scans the reference day and prefers the **morning** crossing. Both crossings
    are golden hour and either would be defensible on its own; morning wins for
    a reason that has nothing to do with astronomy. The viewer opens every scene
    from the south-east looking north-west, so an evening sun in the west sits
    almost exactly in the default view direction and the terrain opens backlit
    and dark. A morning sun in the east-north-east falls behind the camera and
    rakes across the relief instead. Measured on Zermatt: the evening angle
    (288 degrees) put the whole foreground in shadow; the morning one lights it.

    Where the sun never enters the band -- a polar scene, or any latitude in the
    wrong season -- the day's highest elevation is used instead, so the scene is
    still lit rather than left in darkness.

    Args:
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        ``(instant_utc, azimuth_deg, elevation_deg)``.
    """
    start = _dt.datetime.combine(
        _REFERENCE_DATE, _dt.time(0, 0), tzinfo=_dt.timezone.utc)
    steps = (24 * 60) // _STEP_MINUTES

    best_in_band: tuple[float, _dt.datetime, float, float] | None = None
    best_overall: tuple[float, _dt.datetime, float, float] | None = None
    low, high = _ELEVATION_BAND

    for i in range(steps):
        when = start + _dt.timedelta(minutes=i * _STEP_MINUTES)
        az, el = solar_position(latitude, longitude, when)
        if best_overall is None or el > best_overall[0]:
            best_overall = (el, when, az, el)
        if not (low <= el <= high):
            continue
        # Azimuth before due south means the sun is still climbing in the east.
        morning = az < 180.0
        # Rank: prefer the morning crossing, then proximity to the target.
        score = abs(el - GOLDEN_ELEVATION_DEG) + (0.0 if morning else 1000.0)
        if best_in_band is None or score < best_in_band[0]:
            best_in_band = (score, when, az, el)

    chosen = best_in_band or best_overall
    assert chosen is not None  # the scan always records an overall best
    _, when, az, el = chosen
    return when, az, el


def scene_lighting(
    latitude: float | None, longitude: float | None
) -> dict[str, Any] | None:
    """Build the cosmetic lighting payload for a scene, if it has coordinates.

    Args:
        latitude: Scene centre latitude in degrees, or ``None``.
        longitude: Scene centre longitude in degrees, or ``None``.

    Returns:
        A JSON-serialisable lighting block, or ``None`` when the scene has no
        coordinates or the solar library is unavailable. ``None`` is a normal
        outcome, not an error: the viewer has a fixed fallback angle, and a
        scene must never fail to open because the sun could not be placed.
    """
    if latitude is None or longitude is None:
        return None
    try:
        when, azimuth_deg, elevation_deg = _golden_hour(
            float(latitude), float(longitude))
    except Exception as exc:  # noqa: BLE001 - lighting must never break a scene
        logger.warning(
            "Could not compute a sun position for %.4f, %.4f: %s. The viewer "
            "will use its fixed fallback angle.", latitude, longitude, exc)
        return None

    return {
        "sun_azimuth_deg": round(azimuth_deg, 3),
        "sun_elevation_deg": round(elevation_deg, 3),
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "instant_utc": when.isoformat(),
        "library": "astral 3.2",
        "cosmetic": True,
        "note": (
            "Sun position is real for this scene's coordinates and the stated "
            "instant, but it is a rendering choice and nothing more. It does "
            "not make the surface it lights any more accurate, and shadow "
            "direction is not evidence of anything."
        ),
    }


def centre_latlon(
    georeferencing: dict[str, Any] | None, width: int, height: int
) -> tuple[float, float] | None:
    """Return a scene's centre as ``(latitude, longitude)`` in degrees.

    Args:
        georeferencing: The scene's recorded ``{"crs", "transform"}`` block, or
            ``None`` for imagery that carries none.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        ``(latitude, longitude)``, or ``None`` when the scene is not
        georeferenced or the transform cannot be interpreted. ``None`` is a
        normal outcome for every GAMUS tile.
    """
    if not georeferencing:
        return None
    crs = georeferencing.get("crs")
    transform = georeferencing.get("transform")
    if not crs or not transform or len(transform) < 6:
        return None
    try:
        from rasterio.transform import Affine
        from rasterio.warp import transform as warp_transform

        affine = Affine(*[float(v) for v in transform[:6]])
        x, y = affine @ (width / 2.0, height / 2.0)
        lons, lats = warp_transform(crs, "EPSG:4326", [x], [y])
        return float(lats[0]), float(lons[0])
    except Exception as exc:  # noqa: BLE001 - lighting must never break a scene
        logger.warning(
            "Could not locate scene centre for lighting (crs=%s): %s", crs, exc)
        return None


def lighting_for_scene(
    georeferencing: dict[str, Any] | None, width: int, height: int
) -> dict[str, Any] | None:
    """Build a scene's lighting block straight from its recorded georeferencing.

    This is the one call a scene writer needs.

    Args:
        georeferencing: The scene's ``{"crs", "transform"}`` block, or ``None``.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        The lighting block, or ``None`` when the scene has no coordinates.
    """
    located = centre_latlon(georeferencing, width, height)
    if located is None:
        return None
    return scene_lighting(*located)
