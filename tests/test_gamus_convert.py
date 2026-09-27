"""Tests for the GAMUS HDF5 converter.

Fixtures synthesise ``.h5`` files rather than reading ``sample_data/``, so the
suite stays fast and runs in a fresh clone with no dataset present.

The emphasis is on the two things that would corrupt ground truth silently:
nDSM values surviving conversion bit-for-bit, and the converter refusing to
guess when it meets a file variant it does not recognise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py", reason="tools deps: pip install -r requirements-tools.txt")

from tools.gamus_convert import (  # noqa: E402  (after importorskip)
    GAMUS_CLASSES,
    ConversionError,
    convert_all,
    convert_tile,
    discover_triplets,
    main,
)

SIZE = 16


def _write_h5(path: Path, array: np.ndarray) -> Path:
    """Write one array as a GAMUS-style ``.h5`` with a single ``image`` dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("image", data=array)
    return path


def _rgb(seed: int = 0) -> np.ndarray:
    """Deterministic uint8 RGB tile."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)


def _ndsm(negatives: bool = False) -> np.ndarray:
    """Float32 nDSM with awkward fractional values, optionally sub-zero."""
    values = np.linspace(0.0, 31.4159, SIZE * SIZE, dtype=np.float32).reshape(SIZE, SIZE)
    if negatives:
        values[0, :4] = [-5.0, -2.75, -0.125, -0.001]
    return values


def _labels(dtype: str = "uint8") -> np.ndarray:
    """Label raster covering every known class value."""
    flat = np.resize(np.arange(7), SIZE * SIZE).reshape(SIZE, SIZE)
    return flat.astype(dtype)


def _make_tile(root: Path, stem: str, variant: str = "_RGB", *,
               label_dtype: str = "uint8", negatives: bool = False,
               split: str | None = None, seed: int = 0) -> None:
    """Write a complete triplet, flat or in the published layout."""
    if split:
        _write_h5(root / "images" / split / f"{stem}{variant}.h5", _rgb(seed))
        _write_h5(root / "heights" / split / f"{stem}_AGL.h5", _ndsm(negatives))
        _write_h5(root / "classes" / split / f"{stem}_CLS.h5", _labels(label_dtype))
    else:
        _write_h5(root / f"{stem}{variant}.h5", _rgb(seed))
        _write_h5(root / f"{stem}_AGL.h5", _ndsm(negatives))
        _write_h5(root / f"{stem}_CLS.h5", _labels(label_dtype))


class TestDiscovery:
    """Finding triplets across both layouts and both filename variants."""

    def test_finds_flat_layout(self, tmp_path: Path) -> None:
        """A flat directory is what a partial download looks like."""
        _make_tile(tmp_path, "DC_01_25")
        found = discover_triplets(tmp_path)
        assert len(found) == 1
        assert found[0].stem == "DC_01_25"
        assert found[0].city == "DC"
        assert found[0].split == "unknown"

    def test_finds_published_layout_with_splits(self, tmp_path: Path) -> None:
        """images/heights/classes each split into train/val/test."""
        _make_tile(tmp_path, "DC_01_25", split="train")
        _make_tile(tmp_path, "PHL_0451", split="val")
        found = discover_triplets(tmp_path)
        assert {t.split for t in found} == {"train", "val"}

    def test_splits_filter(self, tmp_path: Path) -> None:
        """--splits restricts what is converted."""
        _make_tile(tmp_path, "DC_01_25", split="train")
        _make_tile(tmp_path, "PHL_0451", split="val")
        found = discover_triplets(tmp_path, splits=("train",))
        assert [t.stem for t in found] == ["DC_01_25"]

    def test_handles_both_filename_variants(self, tmp_path: Path) -> None:
        """DC/PHL use _RGB, NYC uses _IMG; both must resolve to the same shape."""
        _make_tile(tmp_path, "DC_01_25", "_RGB")
        _make_tile(tmp_path, "NYC_22835", "_IMG")
        found = {t.stem: t for t in discover_triplets(tmp_path)}
        assert found["DC_01_25"].variant == "_RGB"
        assert found["NYC_22835"].variant == "_IMG"
        for triplet in found.values():
            assert triplet.ndsm.name.endswith("_AGL.h5")
            assert triplet.labels.name.endswith("_CLS.h5")

    def test_unrecognised_variant_fails_loudly(self, tmp_path: Path) -> None:
        """A third spelling means an assumption broke; it must not be guessed at."""
        _write_h5(tmp_path / "DC_01_25_VNIR.h5", _rgb())
        _write_h5(tmp_path / "DC_01_25_AGL.h5", _ndsm())
        _write_h5(tmp_path / "DC_01_25_CLS.h5", _labels())
        # An unknown suffix is not treated as RGB, so nothing is discovered...
        assert discover_triplets(tmp_path) == []
        # ...and naming it explicitly is rejected rather than guessed.
        from tools.gamus_convert import _split_stem

        with pytest.raises(ConversionError, match="unrecognised RGB filename variant"):
            _split_stem(tmp_path / "DC_01_25_VNIR.h5")

    def test_missing_counterpart_fails_loudly(self, tmp_path: Path) -> None:
        """A tile without its nDSM is unusable and must not be silently skipped."""
        _write_h5(tmp_path / "DC_01_25_RGB.h5", _rgb())
        _write_h5(tmp_path / "DC_01_25_CLS.h5", _labels())
        with pytest.raises(ConversionError, match="nDSM counterpart is missing"):
            discover_triplets(tmp_path)

    def test_missing_directory_is_reported(self, tmp_path: Path) -> None:
        """A wrong --input path fails before anything is written."""
        with pytest.raises(ConversionError, match="does not exist"):
            discover_triplets(tmp_path / "absent")


class TestConversion:
    """What lands on disk, and whether ground truth survives intact."""

    def test_ndsm_is_preserved_bit_for_bit_as_float32(self, tmp_path: Path) -> None:
        """The whole point: nDSM is ground truth and must not be quantised.

        Deliberately uses fractional metre values — an 8-bit or integer-metre
        round trip would destroy them, which is exactly the bug to prevent.
        """
        _make_tile(tmp_path, "DC_01_25", negatives=True)
        out = tmp_path / "out"
        record = convert_tile(discover_triplets(tmp_path)[0], out)
        written = np.load(record["outputs"]["ndsm_npy"])
        assert written.dtype == np.float32
        assert np.array_equal(written, _ndsm(negatives=True)), (
            "nDSM values changed during conversion"
        )

    def test_rgb_png_round_trips_exactly(self, tmp_path: Path) -> None:
        """PNG is lossless, so the pixels Stage 1 sees are the GAMUS pixels."""
        from PIL import Image

        _make_tile(tmp_path, "DC_01_25", seed=3)
        out = tmp_path / "out"
        record = convert_tile(discover_triplets(tmp_path)[0], out)
        with Image.open(record["outputs"]["rgb_png"]) as handle:
            assert np.array_equal(np.asarray(handle), _rgb(3))

    def test_labels_become_uint8_from_either_source_dtype(self, tmp_path: Path) -> None:
        """DC stores labels float32, NYC/PHL uint8; both normalise identically."""
        _make_tile(tmp_path / "dc", "DC_01_25", label_dtype="float32")
        _make_tile(tmp_path / "nyc", "NYC_22835", "_IMG", label_dtype="uint8")
        arrays = []
        for sub in ("dc", "nyc"):
            record = convert_tile(discover_triplets(tmp_path / sub)[0], tmp_path / "out" / sub)
            written = np.load(record["outputs"]["labels_npy"])
            assert written.dtype == np.uint8
            arrays.append(written)
        assert np.array_equal(arrays[0], arrays[1])

    def test_no_crs_is_written_anywhere(self, tmp_path: Path) -> None:
        """Inventing a CRS would let a relative result look georeferenced."""
        _make_tile(tmp_path, "DC_01_25")
        record = convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")
        assert record["georeferencing"] is None
        assert "no CRS" in record["georeferencing_note"] or "not georeferenced" in (
            record["georeferencing_note"]
        )
        assert not list((tmp_path / "out").glob("*.tif"))
        assert not list((tmp_path / "out").glob("*.tfw"))


class TestMalformedInput:
    """Every unrecognised encoding must raise rather than be coerced."""

    def test_unexpected_label_dtype_is_rejected(self, tmp_path: Path) -> None:
        """int16 labels mean the dataset changed; refuse to cast blindly."""
        _make_tile(tmp_path, "DC_01_25")
        _write_h5(tmp_path / "DC_01_25_CLS.h5", _labels("int16"))
        with pytest.raises(ConversionError, match="unexpected label dtype"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")

    def test_non_integer_float_labels_are_rejected(self, tmp_path: Path) -> None:
        """Class indices that are not whole numbers are not class indices."""
        _make_tile(tmp_path, "DC_01_25")
        _write_h5(tmp_path / "DC_01_25_CLS.h5", _labels("float32") + 0.5)
        with pytest.raises(ConversionError, match="non-integer values"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")

    def test_unknown_label_value_is_rejected(self, tmp_path: Path) -> None:
        """A 7th class would silently corrupt every per-class metric."""
        _make_tile(tmp_path, "DC_01_25")
        bad = _labels()
        bad[0, 0] = 9
        _write_h5(tmp_path / "DC_01_25_CLS.h5", bad)
        with pytest.raises(ConversionError, match="outside the known GAMUS"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")

    def test_shape_mismatch_is_rejected(self, tmp_path: Path) -> None:
        """The three rasters must be co-registered pixel for pixel."""
        _make_tile(tmp_path, "DC_01_25")
        _write_h5(tmp_path / "DC_01_25_AGL.h5", np.zeros((8, 8), np.float32))
        with pytest.raises(ConversionError, match="disagree on shape"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")

    def test_non_uint8_rgb_is_rejected(self, tmp_path: Path) -> None:
        """Rescaling imagery of an unexpected depth would be a silent guess."""
        _make_tile(tmp_path, "DC_01_25")
        _write_h5(tmp_path / "DC_01_25_RGB.h5",
                  _rgb().astype(np.uint16) * 100)
        with pytest.raises(ConversionError, match="expected uint8 RGB"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")

    def test_missing_image_dataset_is_reported(self, tmp_path: Path) -> None:
        """A .h5 without the expected key is not a GAMUS tile."""
        _make_tile(tmp_path, "DC_01_25")
        with h5py.File(tmp_path / "DC_01_25_AGL.h5", "w") as handle:
            handle.create_dataset("heights", data=_ndsm())
        with pytest.raises(ConversionError, match="no 'image' dataset"):
            convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")


class TestManifest:
    """Provenance from GAMUS .h5 through to depth map must stay intact."""

    @pytest.fixture()
    def manifest(self, tmp_path: Path) -> dict:
        """Convert a three-city mix and return the manifest."""
        _make_tile(tmp_path / "src", "DC_01_25", label_dtype="float32", split="train")
        _make_tile(tmp_path / "src", "NYC_22835", "_IMG", negatives=True, split="train")
        _make_tile(tmp_path / "src", "PHL_0451", split="val")
        return convert_all(tmp_path / "src", tmp_path / "out")

    def test_records_source_paths_city_split_and_variant(self, manifest: dict) -> None:
        """Each tile traces back to the exact .h5 files it came from."""
        by_stem = {t["stem"]: t for t in manifest["tiles"]}
        nyc = by_stem["NYC_22835"]
        assert nyc["city"] == "NYC"
        assert nyc["split"] == "train"
        assert nyc["filename_variant"] == "_IMG"
        assert nyc["source"]["rgb_h5"].endswith("NYC_22835_IMG.h5")
        assert nyc["source"]["ndsm_h5"].endswith("NYC_22835_AGL.h5")
        assert nyc["source"]["labels_h5"].endswith("NYC_22835_CLS.h5")

    def test_records_original_dtypes(self, manifest: dict) -> None:
        """The per-city label dtype difference is recorded, not smoothed away."""
        by_stem = {t["stem"]: t for t in manifest["tiles"]}
        assert by_stem["DC_01_25"]["original_dtypes"]["labels"] == "float32"
        assert by_stem["NYC_22835"]["original_dtypes"]["labels"] == "uint8"

    def test_records_conversions_applied(self, manifest: dict) -> None:
        """A cast is a change to ground truth metadata and must be logged."""
        by_stem = {t["stem"]: t for t in manifest["tiles"]}
        dc = " ".join(by_stem["DC_01_25"]["conversions"])
        assert "float32 -> uint8" in dc
        assert all(t["conversions"] for t in manifest["tiles"])

    def test_negative_flag_is_per_tile_and_correct(self, manifest: dict) -> None:
        """The flag the validation harness stratifies on."""
        by_stem = {t["stem"]: t for t in manifest["tiles"]}
        assert by_stem["NYC_22835"]["has_negative_values"] is True
        assert by_stem["NYC_22835"]["negative_pixel_count"] == 4
        assert by_stem["DC_01_25"]["has_negative_values"] is False
        assert manifest["tiles_with_negative_ndsm"] == ["NYC_22835"]

    def test_records_the_nodata_ambiguity(self, manifest: dict) -> None:
        """No sentinel exists; that has to travel with the data."""
        note = manifest["nodata_note"]
        assert "NO nodata sentinel" in note
        assert "PHL" in note
        assert "has_negative_values" in note

    def test_records_the_class_map(self, manifest: dict) -> None:
        """A consumer must not have to re-derive the label mapping."""
        assert manifest["class_map"]["3"] == "building"
        assert manifest["class_map"]["0"] == "unlabeled"
        assert len(manifest["class_map"]) == len(GAMUS_CLASSES)

    def test_ndsm_units_are_stated(self, manifest: dict) -> None:
        """Units say height above ground, not DSM; the terms must not blur."""
        stats = manifest["tiles"][0]["ndsm_statistics"]
        assert "metres above ground" in stats["units"]
        assert "DSM - DTM" in stats["units"]

    def test_outputs_listed_in_manifest_exist(self, manifest: dict) -> None:
        """A manifest that references a missing file is worse than none."""
        for tile in manifest["tiles"]:
            for path in tile["outputs"].values():
                assert Path(path).is_file(), f"manifest references missing {path}"


class TestCli:
    """The command-line surface."""

    def test_end_to_end_run_writes_manifest(self, tmp_path: Path) -> None:
        """The documented invocation, start to finish."""
        _make_tile(tmp_path / "src", "DC_01_25", split="train")
        out = tmp_path / "out"
        assert main(["--input", str(tmp_path / "src"), "--output-dir", str(out)]) == 0
        manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
        assert manifest["tile_count"] == 1
        assert manifest["schema_version"]

    def test_limit_is_respected(self, tmp_path: Path) -> None:
        """--limit keeps a smoke run cheap on an 80 GB dataset."""
        for i in range(4):
            _make_tile(tmp_path / "src", f"DC_01_{i:02d}", split="train")
        out = tmp_path / "out"
        assert main(["--input", str(tmp_path / "src"), "--output-dir", str(out),
                     "--limit", "2"]) == 0
        assert json.loads((out / "MANIFEST.json").read_text())["tile_count"] == 2

    def test_bad_input_exits_non_zero(self, tmp_path: Path) -> None:
        """A conversion error is reported as a clean exit code, not a traceback."""
        assert main(["--input", str(tmp_path / "absent"),
                     "--output-dir", str(tmp_path / "out")]) == 2


class TestFloorDiagnostics:
    """Floor statistics, which distinguish a fill value from real terrain.

    Measured across 36 GAMUS tiles, the three cities disagree: DC minima are
    only ever exactly 0.000 or exactly -5.000 (up to 81% of a tile at that one
    value), NYC has arbitrary fractional minima with no common floor, and PHL
    is strictly positive. A harness that pools them without noticing would be
    averaging three different ground-truth conventions.
    """

    def test_flags_a_hard_floor(self, tmp_path: Path) -> None:
        """A tile with most pixels at one exact minimum is flagged as such."""
        values = _ndsm()
        values[:, :] = -5.0
        values[0, 0] = 12.5
        _make_tile(tmp_path, "DC_45_21")
        _write_h5(tmp_path / "DC_45_21_AGL.h5", values)
        record = convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")
        floor = record["ndsm_floor"]
        assert floor["min_value"] == -5.0
        assert floor["fraction_at_min"] > 0.99
        assert floor["strictly_positive"] is False

    def test_flags_strictly_positive_tiles(self, tmp_path: Path) -> None:
        """PHL-style tiles never take zero, which a clip-at-zero would produce."""
        values = np.full((SIZE, SIZE), 0.004, dtype=np.float32)
        values[0, 0] = 30.0
        _make_tile(tmp_path, "PHL_0451")
        _write_h5(tmp_path / "PHL_0451_AGL.h5", values)
        record = convert_tile(discover_triplets(tmp_path)[0], tmp_path / "out")
        assert record["ndsm_floor"]["strictly_positive"] is True
        assert record["has_negative_values"] is False
        assert record["zero_fraction"] == 0.0

    def test_nodata_note_records_the_three_way_split(self, tmp_path: Path) -> None:
        """The measured per-city divergence must travel with the data."""
        _make_tile(tmp_path / "src", "DC_01_25", split="train")
        manifest = convert_all(tmp_path / "src", tmp_path / "out")
        note = manifest["nodata_note"]
        assert "-5.000" in note
        assert "three DIFFERENT conventions" in note or "three" in note
        assert "Do NOT pool" in note
