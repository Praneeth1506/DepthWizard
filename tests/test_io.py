"""Unit tests for input discovery, decoding, and the memory guard.

Test imagery is synthesised into pytest's ``tmp_path`` — ``sample_data/`` is
left for real imagery and nothing here depends on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from stage1_depth.config import Stage1Config
from stage1_depth.errors import (
    ImageTooLargeError,
    InputError,
    UnreadableImageError,
)
from stage1_depth.io_utils import (
    check_memory_budget,
    discover_inputs,
    estimate_working_set_bytes,
    load_image,
)

CONFIG = Stage1Config()


def _rgb_array(height: int = 32, width: int = 48) -> np.ndarray:
    """Build a deterministic uint8 RGB test image."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _write_png(path: Path, array: np.ndarray, mode: str = "RGB") -> Path:
    """Write an array to a PNG in the given Pillow mode."""
    Image.fromarray(array, mode=mode).save(path)
    return path


def _write_geotiff(
    path: Path,
    array: np.ndarray,
    crs: str | None = "EPSG:32617",
    dtype: str = "uint8",
    nodata: float | None = None,
    colorinterp: list[rasterio.enums.ColorInterp] | None = None,
) -> Path:
    """Write a (bands, height, width) array as a GeoTIFF, optionally georeferenced."""
    bands, height, width = array.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": bands,
        "dtype": dtype,
        "transform": from_origin(500000.0, 4649776.0, 0.3, 0.3),
    }
    if crs:
        profile["crs"] = CRS.from_string(crs)
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(array.astype(dtype))
        if colorinterp:
            dataset.colorinterp = colorinterp
    return path


class TestDiscoverInputs:
    """Resolving --input into a list of files."""

    def test_single_file_is_returned_directly(self, tmp_path: Path) -> None:
        """Pointing at one file processes that file, whatever its suffix."""
        path = _write_png(tmp_path / "scene.png", _rgb_array())
        assert discover_inputs(path, CONFIG.extensions) == [path]

    def test_directory_is_filtered_and_sorted(self, tmp_path: Path) -> None:
        """Batch mode picks up supported extensions in a stable order."""
        _write_png(tmp_path / "b.png", _rgb_array())
        _write_png(tmp_path / "a.png", _rgb_array())
        (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
        found = discover_inputs(tmp_path, CONFIG.extensions)
        assert [p.name for p in found] == ["a.png", "b.png"]

    def test_recursive_walks_subdirectories(self, tmp_path: Path) -> None:
        """--recursive is opt-in, so the flat walk must not descend."""
        nested = tmp_path / "tiles"
        nested.mkdir()
        _write_png(nested / "deep.png", _rgb_array())
        with pytest.raises(InputError):
            discover_inputs(tmp_path, CONFIG.extensions, recursive=False)
        assert len(discover_inputs(tmp_path, CONFIG.extensions, recursive=True)) == 1

    def test_missing_path_is_reported(self, tmp_path: Path) -> None:
        """A wrong --input path fails before the checkpoint is loaded."""
        with pytest.raises(InputError, match="does not exist"):
            discover_inputs(tmp_path / "absent", CONFIG.extensions)

    def test_empty_directory_is_reported_with_the_extensions_tried(
        self, tmp_path: Path
    ) -> None:
        """The message says what was looked for, so the fix is obvious."""
        with pytest.raises(InputError, match="No supported images"):
            discover_inputs(tmp_path, CONFIG.extensions)


class TestPillowInputs:
    """PNG/JPEG decoding, including the alpha-handling requirement."""

    def test_rgb_png_round_trips(self, tmp_path: Path) -> None:
        """A plain RGB PNG is loaded unchanged and is not georeferenced."""
        array = _rgb_array()
        loaded = load_image(_write_png(tmp_path / "scene.png", array), CONFIG)
        assert loaded.reader == "pillow"
        assert loaded.rgb.dtype == np.uint8
        assert np.array_equal(loaded.rgb, array)
        assert not loaded.is_georeferenced
        assert loaded.crs is None

    def test_jpeg_is_read_as_rgb(self, tmp_path: Path) -> None:
        """JPEG is lossy, so check the shape and dtype rather than the values."""
        path = tmp_path / "scene.jpg"
        Image.fromarray(_rgb_array(64, 64), mode="RGB").save(path, quality=95)
        loaded = load_image(path, CONFIG)
        assert loaded.rgb.shape == (64, 64, 3)
        assert loaded.rgb.dtype == np.uint8

    def test_alpha_is_not_composited_onto_black(self, tmp_path: Path) -> None:
        """The core alpha requirement: transparent pixels keep their RGB values.

        Compositing onto black would darken transparent regions, and the depth
        model would turn that fabricated darkness into fabricated terrain.
        """
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[..., 0] = 200  # strong red everywhere
        rgba[..., 1] = 100
        rgba[..., 2] = 50
        rgba[..., 3] = 255
        rgba[:8, :, 3] = 0  # top half fully transparent
        loaded = load_image(_write_png(tmp_path / "alpha.png", rgba, "RGBA"), CONFIG)

        assert loaded.alpha_present
        assert np.array_equal(loaded.rgb[:8], rgba[:8, :, :3]), (
            "transparent pixels were altered; they must keep their stored RGB"
        )
        assert loaded.nonopaque_fraction == pytest.approx(0.5)
        assert loaded.valid_mask is not None
        assert not loaded.valid_mask[:8].any()
        assert loaded.valid_mask[8:].all()

    def test_fully_opaque_alpha_leaves_no_mask(self, tmp_path: Path) -> None:
        """An RGBA image with no transparency needs no validity mask."""
        rgba = np.dstack([_rgb_array(16, 16), np.full((16, 16), 255, np.uint8)])
        loaded = load_image(_write_png(tmp_path / "opaque.png", rgba, "RGBA"), CONFIG)
        assert loaded.alpha_present
        assert loaded.valid_mask is None
        assert loaded.nonopaque_fraction == 0.0

    def test_greyscale_is_promoted_to_three_channels(self, tmp_path: Path) -> None:
        """The model needs three channels; a note records the conversion."""
        grey = (np.arange(16 * 16, dtype=np.uint8).reshape(16, 16))
        loaded = load_image(_write_png(tmp_path / "grey.png", grey, "L"), CONFIG)
        assert loaded.rgb.shape == (16, 16, 3)
        assert any("converted to RGB" in note for note in loaded.notes)

    def test_palette_transparency_is_surfaced(self, tmp_path: Path) -> None:
        """Palette images hide alpha in the palette; it must not be lost."""
        path = tmp_path / "palette.png"
        Image.fromarray(_rgb_array(16, 16), mode="RGB").convert(
            "P", palette=Image.Palette.ADAPTIVE
        ).save(path, transparency=0)
        loaded = load_image(path, CONFIG)
        assert loaded.rgb.shape == (16, 16, 3)
        assert any("palette" in note for note in loaded.notes)


class TestGeoTiffInputs:
    """GeoTIFF decoding, band selection, and CRS preservation."""

    def test_crs_and_transform_are_preserved(self, tmp_path: Path) -> None:
        """Stage 1 does not use georeferencing but must carry it to Stage 2."""
        array = np.moveaxis(_rgb_array(24, 32), -1, 0)
        loaded = load_image(_write_geotiff(tmp_path / "geo.tif", array), CONFIG)
        assert loaded.reader == "rasterio"
        assert loaded.is_georeferenced
        assert "32617" in str(loaded.crs)
        assert loaded.transform is not None
        assert loaded.transform[0] == pytest.approx(0.3)
        assert np.array_equal(loaded.rgb, np.moveaxis(array, 0, -1))

    def test_tiff_without_crs_is_not_georeferenced(self, tmp_path: Path) -> None:
        """A plain TIFF routes to Stage 2's relative-only branch, with a note."""
        array = np.moveaxis(_rgb_array(16, 16), -1, 0)
        loaded = load_image(
            _write_geotiff(tmp_path / "plain.tif", array, crs=None), CONFIG
        )
        assert not loaded.is_georeferenced
        assert any("No CRS" in note for note in loaded.notes)

    def test_four_band_file_uses_colorinterp_tags(self, tmp_path: Path) -> None:
        """Declared band roles win over positional assumptions."""
        from rasterio.enums import ColorInterp

        bands = np.stack(
            [np.full((16, 16), value, np.uint8) for value in (10, 20, 30, 40)]
        )
        path = _write_geotiff(
            tmp_path / "rgbnir.tif",
            bands,
            colorinterp=[
                ColorInterp.blue,
                ColorInterp.green,
                ColorInterp.red,
                ColorInterp.undefined,
            ],
        )
        loaded = load_image(path, CONFIG)
        assert loaded.bands_used == (3, 2, 1), "colorinterp order must be honoured"
        assert "colorinterp" in loaded.band_selection_reason
        assert loaded.rgb[0, 0, 0] == 30  # band 3 is tagged red

    def test_untagged_multiband_falls_back_to_first_three_with_a_reason(
        self, tmp_path: Path
    ) -> None:
        """The assumption is recorded rather than made silently."""
        from rasterio.enums import ColorInterp

        bands = np.stack(
            [np.full((16, 16), value, np.uint8) for value in (11, 22, 33, 44, 55)]
        )
        path = _write_geotiff(
            tmp_path / "multi.tif",
            bands,
            colorinterp=[ColorInterp.undefined] * 5,
        )
        loaded = load_image(path, CONFIG)
        assert loaded.bands_used == (1, 2, 3)
        assert "assumed to be R, G, B" in loaded.band_selection_reason
        assert "2 band(s)" in loaded.band_selection_reason  # 5 - 3 ignored

    def test_single_band_is_replicated(self, tmp_path: Path) -> None:
        """Panchromatic input becomes a neutral greyscale RGB."""
        band = np.arange(256, dtype=np.uint8).reshape(1, 16, 16)
        loaded = load_image(_write_geotiff(tmp_path / "pan.tif", band), CONFIG)
        assert loaded.bands_used == (1, 1, 1)
        assert np.array_equal(loaded.rgb[..., 0], loaded.rgb[..., 2])
        assert "replicated" in loaded.band_selection_reason

    def test_uint16_is_percentile_stretched(self, tmp_path: Path) -> None:
        """16-bit satellite data must be stretched, not truncated to 8 bits."""
        bands = np.stack(
            [
                np.linspace(1000, 5000, 16 * 16).reshape(16, 16).astype(np.uint16)
                for _ in range(3)
            ]
        )
        loaded = load_image(
            _write_geotiff(tmp_path / "wide.tif", bands, dtype="uint16"), CONFIG
        )
        assert loaded.original_dtype == "uint16"
        assert loaded.rgb.dtype == np.uint8
        assert loaded.rgb.min() == 0 and loaded.rgb.max() == 255, (
            "the stretch should use the full 8-bit range"
        )
        assert any("percentile stretch" in note for note in loaded.notes)

    def test_nodata_is_flagged_and_excluded_from_the_stretch(
        self, tmp_path: Path
    ) -> None:
        """A nodata border must not drag the contrast stretch around."""
        bands = np.stack(
            [np.full((16, 16), 3000, dtype=np.uint16) for _ in range(3)]
        )
        bands[:, :4, :] = 0  # nodata border
        bands[:, 4:, :8] = 2000
        loaded = load_image(
            _write_geotiff(
                tmp_path / "nodata.tif", bands, dtype="uint16", nodata=0.0
            ),
            CONFIG,
        )
        assert loaded.valid_mask is not None
        assert not loaded.valid_mask[:4].any()
        assert any("nodata" in note for note in loaded.notes)


class TestFailureModes:
    """Bad inputs must produce actionable errors, never a raw traceback."""

    def test_corrupt_png_is_reported_clearly(self, tmp_path: Path) -> None:
        """Random bytes with a .png suffix name the file and suggest a check."""
        path = tmp_path / "broken.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 20)
        with pytest.raises(UnreadableImageError) as excinfo:
            load_image(path, CONFIG)
        assert "broken.png" in str(excinfo.value)
        assert excinfo.value.remedy

    def test_truncated_geotiff_is_reported_clearly(self, tmp_path: Path) -> None:
        """A half-copied GeoTIFF suggests gdalinfo rather than raising RasterioIOError."""
        array = np.moveaxis(_rgb_array(64, 64), -1, 0)
        path = _write_geotiff(tmp_path / "cut.tif", array)
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])
        with pytest.raises(UnreadableImageError) as excinfo:
            load_image(path, CONFIG)
        assert "gdalinfo" in str(excinfo.value)

    def test_empty_file_is_reported(self, tmp_path: Path) -> None:
        """A zero-byte file is a failed download, and the message says so."""
        path = tmp_path / "empty.png"
        path.touch()
        with pytest.raises(UnreadableImageError, match="empty"):
            load_image(path, CONFIG)

    def test_non_image_file_is_reported(self, tmp_path: Path) -> None:
        """A text file renamed to .png is not an image."""
        path = tmp_path / "notes.png"
        path.write_text("this is not an image", encoding="utf-8")
        with pytest.raises(UnreadableImageError):
            load_image(path, CONFIG)

    def test_missing_file_is_reported(self, tmp_path: Path) -> None:
        """load_image on a non-existent path is an InputError, not an OSError."""
        with pytest.raises(InputError, match="Not a file"):
            load_image(tmp_path / "ghost.png", CONFIG)


class TestMemoryGuard:
    """The oversized-image guard, which must fire before allocation."""

    def test_estimate_scales_with_pixel_count(self) -> None:
        """The estimate is linear in pixels; it is used to size the budget."""
        assert estimate_working_set_bytes(2000, 1000) == 2 * estimate_working_set_bytes(
            1000, 1000
        )

    def test_reasonable_image_passes(self) -> None:
        """A normal scene must not trip the guard."""
        check_memory_budget(4000, 4000, CONFIG)

    def test_absurd_image_is_refused_with_a_remedy(self) -> None:
        """A petapixel image fails with advice, rather than being OOM-killed."""
        with pytest.raises(ImageTooLargeError) as excinfo:
            check_memory_budget(20_000_000, 20_000_000, CONFIG)
        message = str(excinfo.value)
        assert "working memory" in message
        assert "gdal_translate" in message
        assert "max-tile-size will not help" in message, (
            "the remedy must not suggest a knob that cannot fix this"
        )

    def test_guard_respects_the_configured_fraction(self) -> None:
        """A stricter fraction refuses images a looser one would accept."""
        strict = Stage1Config(memory_safety_fraction=0.000001)
        with pytest.raises(ImageTooLargeError):
            check_memory_budget(10_000, 10_000, strict)

    def test_oversized_png_is_refused_at_load_time(self, tmp_path: Path) -> None:
        """The guard runs during decode, on a real (small) file with a strict budget."""
        path = _write_png(tmp_path / "scene.png", _rgb_array(256, 256))
        strict = Stage1Config(memory_safety_fraction=1e-9)
        with pytest.raises(ImageTooLargeError):
            load_image(path, strict)


class TestPixelSize:
    """Ground sample distance read from the raster's own transform.

    Hardcoding a GSD would be wrong on any imagery but the one it was typed
    for, and the ISRO evaluation imagery will not share GAMUS's 0.33 m.
    """

    def test_projected_crs_uses_its_own_linear_unit(self, tmp_path: Path) -> None:
        """A UTM raster in metres reports its transform scale directly."""
        array = np.moveaxis(_rgb_array(16, 16), -1, 0)
        path = _write_geotiff(tmp_path / "utm.tif", array, crs="EPSG:32618")
        # _write_geotiff uses a 0.3 m transform.
        assert load_image(path, CONFIG).pixel_size_m == pytest.approx(0.3, rel=1e-9)

    @pytest.mark.parametrize(
        ("latitude", "expected"), [(0.0, 11.13), (45.0, 7.87), (70.0, 3.81)]
    )
    def test_geographic_crs_converts_degrees_at_the_right_latitude(
        self, tmp_path: Path, latitude: float, expected: float
    ) -> None:
        """Degrees become metres using the parallel radius, not a flat constant.

        A naive 111 km/degree would report 11.1 m at every latitude, which is
        wrong by a factor of three at 70 degrees north.
        """
        from rasterio.transform import from_origin

        array = np.moveaxis(_rgb_array(16, 16), -1, 0)
        path = tmp_path / f"geo{latitude}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", height=16, width=16, count=3, dtype="uint8",
            crs=CRS.from_epsg(4326), transform=from_origin(7.0, latitude, 1e-4, 1e-4),
        ) as dataset:
            dataset.write(array)
        assert load_image(path, CONFIG).pixel_size_m == pytest.approx(expected, rel=0.01)

    def test_non_georeferenced_reports_unknown_not_a_default(
        self, tmp_path: Path
    ) -> None:
        """Unknown must stay unknown; a default would silently fake a scale."""
        path = _write_png(tmp_path / "plain.png", _rgb_array())
        assert load_image(path, CONFIG).pixel_size_m is None

    def test_pixel_size_reaches_the_metadata(self, tmp_path: Path) -> None:
        """Downstream stages read it from the sidecar, so it must serialise."""
        array = np.moveaxis(_rgb_array(16, 16), -1, 0)
        path = _write_geotiff(tmp_path / "utm.tif", array, crs="EPSG:32618")
        assert load_image(path, CONFIG).to_dict()["pixel_size_m"] == pytest.approx(0.3)
