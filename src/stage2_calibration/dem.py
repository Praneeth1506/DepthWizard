"""Coarse DEM sources for DEM anchoring.

Fetching is separated from calibration so the demo can run offline. Three
sources are provided:

* :class:`CopernicusGLO30Source` -- Copernicus DEM GLO-30, a **surface** model
  (it includes buildings and vegetation) specified at <4 m absolute vertical
  accuracy LE90, from the public AWS Open Data mirror, cached on disk.
* :class:`SkadiSRTMSource` -- genuine SRTM 1 arc-second (30 m) tiles in HGT
  format from the public ``elevation-tiles-prod`` bucket, cached on disk. A
  **terrain** model at ~16 m LE90; kept as a fallback.
* :class:`LocalDEMSource` -- any DEM raster the user already has, which is
  what a real deployment would use and which needs no network at all.

**Why these sources.** OpenTopography now requires an API key (verified: it
returns HTTP 401 without one), USGS EarthExplorer requires a login, the
Copernicus Data Space Ecosystem's own S3 endpoint requires an account plus S3
keys, and Earth Engine requires a service account. A demo that needs a
credential is a demo that fails in front of a judge. Both shipped network
sources serve tiles over plain HTTPS with **no authentication** (verified live,
not assumed), and every tile is cached after first use so a second run needs no
network.

**Terrain versus surface is a property of the source, not of the calibration.**
Each source declares ``is_surface_model`` and its own ``accuracy_ceiling_m``, so
the calibrator can report the right ceiling and the right caveat without
knowing which DEM it was handed. See :mod:`stage2_calibration.srtm` for why the
distinction changes what the fit means.
"""

from __future__ import annotations

import gzip
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .errors import CalibrationError

__all__ = [
    "DEMTile",
    "DEMSource",
    "SkadiSRTMSource",
    "CopernicusGLO30Source",
    "LocalDEMSource",
    "default_cache_dir",
    "SRTM_VERTICAL_ACCURACY_M",
    "GLO30_VERTICAL_ACCURACY_M",
]

#: SRTM's void marker in HGT files.
HGT_VOID = -32768

#: Public, unauthenticated SRTM 1 arc-second tiles.
SKADI_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{ns}/{name}.hgt.gz"

#: Public, unauthenticated Copernicus DEM GLO-30 COGs (AWS Open Data mirror).
GLO30_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "{name}/{name}.tif"
)

#: SRTM's documented absolute vertical accuracy, in metres (USGS), at LE90.
SRTM_VERTICAL_ACCURACY_M: float = 16.0

#: Copernicus DEM's documented absolute vertical accuracy, in metres, at LE90.
#: From ESA's COP-DEM product specification: "< 4 m (90% linear error)", which
#: applies uniformly to GLO-30, GLO-90 and EEA-10. Quoted on the same LE90 basis
#: as the SRTM figure above, so the two are directly comparable.
GLO30_VERTICAL_ACCURACY_M: float = 4.0


def default_cache_dir(subdir: str = "srtm") -> Path:
    """Return the directory DEM tiles are cached in.

    Args:
        subdir: Per-source cache folder. Sources must not share one: an SRTM
            ``N46E007.hgt.gz`` and a Copernicus ``N46_00_E007_00`` cover the
            same degree of ground with different values and different postings,
            and mixing them in one directory invites exactly the kind of silent
            provenance error this project keeps a MANIFEST to avoid.

    Returns:
        A path under the user's cache directory, created on demand.
    """
    root = Path.home() / ".cache" / "depthwizard" / subdir
    root.mkdir(parents=True, exist_ok=True)
    return root


@dataclass(frozen=True)
class DEMTile:
    """One DEM grid in geographic coordinates.

    Attributes:
        elevations: Float32 elevations in metres, ``NaN`` where the source had
            a void. North-up, row 0 at the northern edge.
        west: Western edge longitude in degrees.
        north: Northern edge latitude in degrees.
        pixel_degrees: East-west grid spacing in degrees.
        source: Human-readable provenance, recorded in the calibration output.
        pixel_degrees_ns: North-south grid spacing in degrees, when it differs
            from the east-west one. ``None`` means the grid is square in
            degrees, which is true of SRTM HGT everywhere and of Copernicus
            GLO-30 only below 50 degrees of latitude. Above that, GLO-30
            decimates *longitude* to keep roughly constant ground spacing, so a
            tile at 52N is 2400x3600 at 1.5 arc-seconds east-west against 1
            arc-second north-south. Collapsing the two onto one number there
            would stretch the reference DEM sideways by 50% and misalign every
            anchor, which is a silent wrong answer rather than a failure.
    """

    elevations: np.ndarray
    west: float
    north: float
    pixel_degrees: float
    source: str
    pixel_degrees_ns: float | None = None

    @property
    def pixel_degrees_north_south(self) -> float:
        """North-south grid spacing in degrees, falling back to the square case."""
        return self.pixel_degrees if self.pixel_degrees_ns is None else self.pixel_degrees_ns

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """Affine transform of this grid, in EPSG:4326."""
        return (self.pixel_degrees, 0.0, self.west,
                0.0, -self.pixel_degrees_north_south, self.north)


class DEMSource(Protocol):
    """Anything that can supply a DEM covering a geographic bounding box.

    Attributes:
        name: Provenance string, recorded beside every number this DEM produces.
        accuracy_ceiling_m: The source's own documented absolute vertical
            accuracy. Nothing fitted against it may be presented as better,
            however small the anchor residual looks.
        is_surface_model: ``True`` for a DSM (heights include buildings and
            vegetation), ``False`` for a bare-terrain DTM. This decides whether
            fitting Stage 1's surface depth against the DEM compares like with
            like; see :mod:`stage2_calibration.srtm`.
        datum: The vertical datum heights are referenced to. Calibrated output
            inherits it, so it has to travel with the number: SRTM is EGM96 and
            GLO-30 is EGM2008, and the two disagree by up to about a metre.
    """

    name: str
    accuracy_ceiling_m: float
    is_surface_model: bool
    datum: str

    def fetch(self, west: float, south: float, east: float, north: float) -> DEMTile:
        """Return a DEM covering the given bounds."""
        ...


@dataclass
class SkadiSRTMSource:
    """SRTM 1 arc-second tiles from the public Skadi endpoint.

    Attributes:
        cache_dir: Where downloaded tiles are kept.
        allow_network: When ``False``, only cached tiles are used. Set this for
            an offline demo so a missing tile fails loudly instead of hanging.
        timeout: Per-request timeout in seconds.
    """

    cache_dir: Path | None = None
    allow_network: bool = True
    timeout: float = 60.0
    name: str = "SRTM 1 arc-second (30 m), Skadi/elevation-tiles-prod"
    accuracy_ceiling_m: float = SRTM_VERTICAL_ACCURACY_M
    #: SRTM is a bare-terrain product: it samples ground, not roofs or canopy.
    is_surface_model: bool = False
    datum: str = "EGM96 geoid (EPSG:5773)"

    def _tile_path(self, lat: int, lon: int) -> tuple[str, Path]:
        """Return the tile name and its cache path for a 1-degree cell."""
        ns = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
        ew = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
        name = f"{ns}{ew}"
        root = self.cache_dir or default_cache_dir("srtm")
        return name, root / f"{name}.hgt.gz"

    def _load_cell(self, lat: int, lon: int) -> np.ndarray | None:
        """Load one 1-degree SRTM cell, downloading it if permitted.

        Args:
            lat: Integer latitude of the cell's southern edge.
            lon: Integer longitude of the cell's western edge.

        Returns:
            Float32 elevations with voids as ``NaN``, or ``None`` if the cell
            is not covered by SRTM (ocean, or outside 60N-56S).

        Raises:
            CalibrationError: If the tile is needed but unavailable offline.
        """
        name, path = self._tile_path(lat, lon)
        if not path.is_file():
            if not self.allow_network:
                raise CalibrationError(
                    f"SRTM tile {name} is not cached and network access is "
                    "disabled.",
                    "Run once with network access to populate the cache, or "
                    "supply your own DEM with a local DEM source.",
                )
            ns = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            url = SKADI_URL.format(ns=ns, name=name)
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    payload = response.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 403 or exc.code == 404:
                    return None  # no SRTM coverage here (ocean or out of range)
                raise CalibrationError(
                    f"Could not download SRTM tile {name}: HTTP {exc.code}.",
                    "Check network access, or supply a local DEM instead.",
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise CalibrationError(
                    f"Could not reach the SRTM tile server for {name}: {exc}",
                    "Check network access, or supply a local DEM instead.",
                ) from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        raw = gzip.decompress(path.read_bytes())
        samples = len(raw) // 2
        side = int(math.isqrt(samples))
        if side * side != samples:
            raise CalibrationError(
                f"SRTM tile {name} is malformed ({samples} samples is not square).",
                "Delete the cached file and try again.",
            )
        # HGT is big-endian signed 16-bit, north-up.
        grid = np.frombuffer(raw, dtype=">i2").reshape(side, side).astype(np.float32)
        grid[grid == HGT_VOID] = np.nan
        return grid

    def fetch(self, west: float, south: float, east: float, north: float) -> DEMTile:
        """Fetch and mosaic every SRTM cell overlapping the bounds.

        Args:
            west: Western bound in degrees.
            south: Southern bound in degrees.
            east: Eastern bound in degrees.
            north: Northern bound in degrees.

        Returns:
            A mosaicked :class:`DEMTile` covering whole degrees around the bounds.

        Raises:
            CalibrationError: If no cell in range has SRTM coverage.
        """
        lat0, lat1 = math.floor(south), math.floor(north)
        lon0, lon1 = math.floor(west), math.floor(east)
        rows = list(range(lat1, lat0 - 1, -1))   # north to south
        cols = list(range(lon0, lon1 + 1))

        cells: dict[tuple[int, int], np.ndarray] = {}
        side = 3601
        for lat in rows:
            for lon in cols:
                grid = self._load_cell(lat, lon)
                if grid is not None:
                    cells[(lat, lon)] = grid
                    side = grid.shape[0]
        if not cells:
            raise CalibrationError(
                f"No SRTM coverage for {west:.3f},{south:.3f} to {east:.3f},{north:.3f}.",
                "SRTM covers 60N to 56S over land only. Supply a local DEM for "
                "imagery outside that range.",
            )

        # Cells overlap by one row/column on their shared edges; drop the
        # duplicate so the mosaic has a uniform posting.
        step = side - 1
        mosaic = np.full((len(rows) * step + 1, len(cols) * step + 1), np.nan, np.float32)
        for r, lat in enumerate(rows):
            for c, lon in enumerate(cols):
                grid = cells.get((lat, lon))
                if grid is None:
                    continue
                mosaic[r * step:r * step + side, c * step:c * step + side] = grid

        return DEMTile(
            elevations=mosaic,
            west=float(cols[0]), north=float(rows[0] + 1),
            pixel_degrees=1.0 / step,
            source=f"{self.name}; tiles {sorted(f'{la},{lo}' for la, lo in cells)}",
        )


@dataclass
class LocalDEMSource:
    """A DEM the user already has on disk. Needs no network.

    Attributes:
        path: Any raster rasterio can open, in a geographic or projected CRS.
        accuracy_ceiling_m: The DEM's own documented vertical accuracy. There is
            no way to infer this from a file, so it defaults to SRTM's 16 m --
            the more pessimistic of the two shipped sources. A caller who knows
            their DEM is better must say so explicitly; the default must never
            flatter an unknown raster.
        is_surface_model: Whether this DEM includes buildings and vegetation.
            Defaults to ``False`` (terrain), which keeps the ground-preferring
            anchor policy switched on. That is the conservative choice: matching
            terrain anchors against a surface DEM costs some anchors, whereas
            the reverse compares roofs against bare ground.
    """

    path: Path
    name: str = "local DEM"
    accuracy_ceiling_m: float = SRTM_VERTICAL_ACCURACY_M
    is_surface_model: bool = False
    datum: str = "unstated (the DEM's own)"

    def fetch(self, west: float, south: float, east: float, north: float) -> DEMTile:
        """Read the local DEM, reprojected to geographic coordinates if needed.

        Args:
            west: Western bound in degrees (used only for the error message).
            south: Southern bound in degrees.
            east: Eastern bound in degrees.
            north: Northern bound in degrees.

        Returns:
            The DEM as a :class:`DEMTile`.

        Raises:
            CalibrationError: If the file cannot be read or has no CRS.
        """
        import rasterio
        from rasterio.warp import calculate_default_transform, reproject

        try:
            with rasterio.open(self.path) as dataset:
                if dataset.crs is None:
                    raise CalibrationError(
                        f"{self.path.name} has no CRS, so it cannot be aligned "
                        "with the image.",
                        "Supply a georeferenced DEM.")
                if dataset.crs.to_epsg() == 4326:
                    band = dataset.read(1, masked=True).filled(np.nan).astype(np.float32)
                    t = dataset.transform
                    return DEMTile(band, float(t.c), float(t.f), abs(float(t.a)),
                                   f"{self.name}: {self.path.name}",
                                   pixel_degrees_ns=abs(float(t.e)))
                transform, width, height = calculate_default_transform(
                    dataset.crs, "EPSG:4326", dataset.width, dataset.height,
                    *dataset.bounds)
                out = np.full((height, width), np.nan, np.float32)
                reproject(
                    source=rasterio.band(dataset, 1), destination=out,
                    src_transform=dataset.transform, src_crs=dataset.crs,
                    dst_transform=transform, dst_crs="EPSG:4326",
                    dst_nodata=np.nan)
                return DEMTile(out, float(transform.c), float(transform.f),
                               abs(float(transform.a)),
                               f"{self.name}: {self.path.name}",
                               pixel_degrees_ns=abs(float(transform.e)))
        except CalibrationError:
            raise
        except Exception as exc:  # noqa: BLE001 - any read failure is the answer
            raise CalibrationError(
                f"Could not read the DEM {self.path}: {exc}",
                "Supply a raster rasterio can open.") from exc


@dataclass
class CopernicusGLO30Source:
    """Copernicus DEM GLO-30 tiles from the public AWS Open Data mirror.

    **Why this source over SRTM.** Two documented advantages, and the second is
    the structural one:

    * **Accuracy.** ESA's COP-DEM specification states absolute vertical
      accuracy ``< 4 m`` at LE90, against SRTM's ~16 m on the same LE90 basis.
      Independent validation against ICESat GLAS reports a global RMSE near
      1.7 m.
    * **It is a DSM, not a DTM.** Copernicus DEM "represents the surface of the
      Earth including buildings, infrastructure and vegetation". SRTM reports
      bare terrain. Stage 1's depth map describes the surface, so a surface
      reference removes the ground-versus-surface mismatch documented in
      ``docs/PROJECT_CONTEXT.md`` section 4.6 rather than merely lowering the
      noise floor around it. It does not remove it entirely: a 30 m posting
      still averages a whole city block, so individual buildings are smoothed
      away even though the product includes them in principle.

    **No credential.** The AWS Open Data mirror serves these COGs over plain
    anonymous HTTPS (verified: ``HTTP 200`` with no signature and no account).
    The Copernicus Data Space Ecosystem's own S3 endpoint needs an account and
    S3 keys, so it is deliberately not used here.

    **Two geometry facts this class has to respect**, both verified against real
    tiles rather than assumed from the naming convention:

    * Tiles are **pixel-centre referenced at a half-pixel offset** -- N46E007
      starts at longitude 6.99986, not 7.0 -- so each tile's own affine
      transform is read from the file instead of being synthesised from its name.
    * Above 50 degrees of latitude the **longitude posting coarsens** to keep
      ground spacing roughly constant. Tiles from two different latitude bands
      cannot be mosaicked onto one uniform grid, and :meth:`fetch` refuses to
      try rather than returning a sideways-stretched reference.

    Attributes:
        cache_dir: Where downloaded tiles are kept. Separate from the SRTM cache.
        allow_network: When ``False``, only cached tiles are used, so a missing
            tile fails loudly instead of hanging. Set this for an offline demo.
        timeout: Per-request timeout in seconds.
    """

    cache_dir: Path | None = None
    allow_network: bool = True
    timeout: float = 120.0
    name: str = (
        "Copernicus DEM GLO-30 (30 m DSM, 2021 release), AWS Open Data "
        "copernicus-dem-30m"
    )
    accuracy_ceiling_m: float = GLO30_VERTICAL_ACCURACY_M
    #: Copernicus DEM includes buildings and vegetation. This is the whole point.
    is_surface_model: bool = True
    datum: str = "EGM2008 geoid (EPSG:3855)"

    @staticmethod
    def tile_name(lat: int, lon: int) -> str:
        """Return the product name of the 1-degree cell with this SW corner.

        Args:
            lat: Integer latitude of the cell's southern edge.
            lon: Integer longitude of the cell's western edge.

        Returns:
            The ``Copernicus_DSM_COG_10_...`` stem, which is both the S3 prefix
            and the file stem inside it.
        """
        ns = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00"
        ew = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00"
        return f"Copernicus_DSM_COG_10_{ns}_{ew}_DEM"

    def _tile_path(self, lat: int, lon: int) -> tuple[str, Path]:
        """Return the tile name and its cache path for a 1-degree cell."""
        name = self.tile_name(lat, lon)
        root = self.cache_dir or default_cache_dir("copernicus-glo30")
        return name, root / f"{name}.tif"

    def _load_cell(
        self, lat: int, lon: int
    ) -> tuple[np.ndarray, float, float, float, float] | None:
        """Load one 1-degree GLO-30 cell, downloading it if permitted.

        Args:
            lat: Integer latitude of the cell's southern edge.
            lon: Integer longitude of the cell's western edge.

        Returns:
            ``(elevations, west, north, pixel_degrees_ew, pixel_degrees_ns)``
            taken from the tile's own transform, or ``None`` if the cell is not
            in the public GLO-30 instance. A 404 here is ordinary: ocean-only
            cells are absent, and a small number of tiles over specific
            countries are withheld from the public instance.

        Raises:
            CalibrationError: If the tile is needed but unavailable offline, or
                cannot be read.
        """
        import rasterio

        name, path = self._tile_path(lat, lon)
        if not path.is_file():
            if not self.allow_network:
                raise CalibrationError(
                    f"Copernicus GLO-30 tile {name} is not cached and network "
                    "access is disabled.",
                    "Run once with network access to populate the cache, or "
                    "supply your own DEM with a local DEM source.",
                )
            url = GLO30_URL.format(name=name)
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as response:
                    payload = response.read()
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    return None  # not in the public GLO-30 instance
                raise CalibrationError(
                    f"Could not download Copernicus GLO-30 tile {name}: "
                    f"HTTP {exc.code}.",
                    "Check network access, or fall back to the SRTM source or a "
                    "local DEM.",
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise CalibrationError(
                    f"Could not reach the Copernicus GLO-30 mirror for {name}: {exc}",
                    "Check network access, or fall back to the SRTM source or a "
                    "local DEM.",
                ) from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write via a temporary name so an interrupted download cannot leave
            # a truncated file that later looks like a valid cache hit.
            partial = path.with_suffix(".tif.partial")
            partial.write_bytes(payload)
            partial.replace(path)

        try:
            with rasterio.open(path) as dataset:
                band = dataset.read(1).astype(np.float32)
                if dataset.nodata is not None:
                    band[band == np.float32(dataset.nodata)] = np.nan
                t = dataset.transform
                return (band, float(t.c), float(t.f), abs(float(t.a)), abs(float(t.e)))
        except Exception as exc:  # noqa: BLE001 - any read failure is the answer
            raise CalibrationError(
                f"Could not read the cached Copernicus GLO-30 tile {path}: {exc}",
                "Delete the cached file and try again.",
            ) from exc

    def fetch(self, west: float, south: float, east: float, north: float) -> DEMTile:
        """Fetch and mosaic every GLO-30 cell overlapping the bounds.

        Args:
            west: Western bound in degrees.
            south: Southern bound in degrees.
            east: Eastern bound in degrees.
            north: Northern bound in degrees.

        Returns:
            A mosaicked :class:`DEMTile` covering whole degrees around the bounds.

        Raises:
            CalibrationError: If no cell in range is in the public instance, or
                if the cells straddle a latitude band where the longitude
                posting changes.
        """
        lat0, lat1 = math.floor(south), math.floor(north)
        lon0, lon1 = math.floor(west), math.floor(east)

        cells: dict[tuple[int, int], tuple[np.ndarray, float, float, float, float]] = {}
        for lat in range(lat1, lat0 - 1, -1):
            for lon in range(lon0, lon1 + 1):
                cell = self._load_cell(lat, lon)
                if cell is not None:
                    cells[(lat, lon)] = cell
        if not cells:
            raise CalibrationError(
                f"No Copernicus GLO-30 coverage for {west:.3f},{south:.3f} to "
                f"{east:.3f},{north:.3f}.",
                "This can be open ocean, or one of the few tiles withheld from "
                "the public GLO-30 instance. Supply a local DEM, or fall back to "
                "the SRTM source.",
            )

        postings = {(round(c[3], 12), round(c[4], 12)) for c in cells.values()}
        if len(postings) != 1:
            raise CalibrationError(
                "This image spans a Copernicus GLO-30 latitude band boundary, "
                f"where the longitude posting changes: found postings {sorted(postings)} "
                "in degrees (east-west, north-south).",
                "GLO-30 coarsens its longitude spacing above 50 degrees of "
                "latitude, so these tiles cannot share one uniform grid. Use a "
                "scene inside a single band, supply a pre-mosaicked local DEM, or "
                "fall back to the SRTM source.",
            )
        px_ew, px_ns = next(iter(postings))

        # Place each tile by its own transform rather than by its name, because
        # the tiles are half-pixel offset from whole degrees.
        mosaic_west = min(c[1] for c in cells.values())
        mosaic_north = max(c[2] for c in cells.values())
        placements: dict[tuple[int, int], tuple[int, int]] = {}
        rows_needed = cols_needed = 0
        for key, (band, tile_west, tile_north, _, _) in cells.items():
            col = (tile_west - mosaic_west) / px_ew
            row = (mosaic_north - tile_north) / px_ns
            if abs(col - round(col)) > 0.01 or abs(row - round(row)) > 0.01:
                raise CalibrationError(
                    f"Copernicus GLO-30 tile {self.tile_name(*key)} does not sit on "
                    "a whole-pixel offset from its neighbours "
                    f"(offset {row:.3f} rows, {col:.3f} columns).",
                    "The tiles cannot be mosaicked without resampling. Supply a "
                    "pre-mosaicked local DEM instead.",
                )
            placements[key] = (int(round(row)), int(round(col)))
            rows_needed = max(rows_needed, int(round(row)) + band.shape[0])
            cols_needed = max(cols_needed, int(round(col)) + band.shape[1])

        mosaic = np.full((rows_needed, cols_needed), np.nan, np.float32)
        for key, (band, _, _, _, _) in cells.items():
            row, col = placements[key]
            mosaic[row:row + band.shape[0], col:col + band.shape[1]] = band

        return DEMTile(
            elevations=mosaic,
            west=mosaic_west,
            north=mosaic_north,
            pixel_degrees=px_ew,
            pixel_degrees_ns=px_ns,
            source=(
                f"{self.name}; tiles "
                f"{sorted(self.tile_name(la, lo) for la, lo in cells)}"
            ),
        )
