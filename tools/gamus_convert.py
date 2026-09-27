#!/usr/bin/env python3
"""Convert GAMUS HDF5 tiles into formats the Stage 1/2 pipeline can consume.

GAMUS ships as HDF5 despite its HuggingFace card advertising ``imagefolder``:
each tile is a ``.h5`` file holding a single dataset named ``image``, with no
attributes and no georeferencing. Stage 1 reads PNG/JPEG/GeoTIFF, so the RGB
has to be converted before it can be used.

**RGB becomes PNG, not GeoTIFF, deliberately.** GAMUS tiles carry no CRS. A
GeoTIFF would need one invented, and a downstream reader would then have no way
to tell a genuinely georeferenced product from a fabricated one — which is
exactly the mistake that turns a relative result into a bogus metric claim.

**nDSM stays float32 metres in ``.npy``.** It is ground truth; quantising it to
8-bit for viewing would destroy the thing being measured. Labels are written as
``uint8`` ``.npy`` for the same reason — lossless and unambiguous, with no
palette to misread.

Every run writes a MANIFEST recording, per tile, where it came from and exactly
what was done to it, so provenance survives from the GAMUS ``.h5`` all the way
to a Stage 1 depth map.

Usage::

    python tools/gamus_convert.py --input /path/to/GAMUS --output-dir data/gamus
    python tools/gamus_convert.py --input ./flat_dir --output-dir out --limit 10

This is a tool, not part of the ``stage1_depth`` package: it needs ``h5py``,
which is in ``requirements-tools.txt`` rather than ``requirements.txt``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "TileTriplet",
    "ConversionError",
    "GAMUS_CLASSES",
    "NODATA_NOTE",
    "discover_triplets",
    "convert_tile",
    "convert_all",
    "main",
]

logger = logging.getLogger("gamus_convert")

#: Label index -> class name. Established empirically (mean nDSM height per
#: label) rather than taken on trust: the paper enumerates six classes as
#: "1. ground; 2. low-vegetation; ..." and value 0 is an unlabeled/ignore class
#: that the paper does not mention. See docs/PROJECT_CONTEXT.md section 5.1.
GAMUS_CLASSES: dict[int, str] = {
    0: "unlabeled",
    1: "ground",
    2: "low-vegetation",
    3: "building",
    4: "water",
    5: "road",
    6: "tree",
}

#: The two RGB filename spellings GAMUS uses. DC and PHL tiles end ``_RGB.h5``;
#: NYC tiles end ``_IMG.h5``. Anything else is rejected rather than guessed at.
RGB_SUFFIXES: tuple[str, ...] = ("_RGB", "_IMG")

#: dtypes seen in the CLS rasters. DC stores labels as float32, NYC and PHL as
#: uint8, for the same six-class label set. Both are accepted and cast; a third
#: dtype means the dataset changed and is an error, not something to coerce.
ALLOWED_LABEL_DTYPES: tuple[str, ...] = ("float32", "uint8")

#: Recorded verbatim in every manifest. This ambiguity cannot be resolved from
#: the files, so it must travel with them.
NODATA_NOTE: str = (
    "GAMUS nDSM rasters carry NO nodata sentinel: no NaN, no -9999. Ground "
    "reads as approximately 0, so 'no data' and 'true ground level' are not "
    "distinguishable in the AGL raster. "
    "MEASURED OVER ~2,000 TILES sampled evenly across every city and split, "
    "the three cities use three DIFFERENT conventions: "
    "(1) DC has exactly TWO distinct tile minima across 1,217 tiles -- 0.000 "
    "and -5.000 -- which is a processing artifact, not terrain; 11.9% of DC "
    "tiles contain -5.000, up to 92.8% of a single tile. "
    "(2) NYC has NO floor: 226 distinct minima across 300 tiles, continuous "
    "fractional negatives, consistent with unclipped LiDAR noise. "
    "(3) PHL DOES have a floor, at exactly 0.000 -- every one of 449 sampled "
    "tiles bottoms there, and its most common values are small positives "
    "(0.003-0.009). Unlike DC's -5.000, PHL's floor coincides with legitimate "
    "ground level and therefore CANNOT be masked without deleting real terrain. "
    "-5.000 is DC-exclusive: 0 of 300 NYC and 0 of 449 PHL tiles contain it. "
    "Use 'has_negative_values' and 'ndsm_floor' to stratify. Do NOT pool a "
    "single RMSE across all three cities."
)

#: Bumped when the manifest layout changes incompatibly.
MANIFEST_SCHEMA_VERSION: str = "1.0"

EXPECTED_RGB_NDIM = 3
EXPECTED_MASK_NDIM = 2
H5_DATASET_KEY = "image"


class ConversionError(RuntimeError):
    """A GAMUS file is missing, malformed, or an unrecognised variant.

    Raised instead of guessing. A silent guess about which band is which, or
    about how labels are encoded, would propagate into ground truth and be
    invisible until the validation numbers were already wrong.
    """


@dataclass(frozen=True)
class TileTriplet:
    """The three ``.h5`` files making up one GAMUS tile.

    Attributes:
        stem: Tile identifier without the modality suffix, e.g. ``DC_01_25``.
        city: Leading token of the stem, e.g. ``DC``, ``NYC``, ``PHL``.
        split: ``train``, ``val``, ``test``, or ``unknown`` for a flat layout.
        variant: Which RGB filename spelling this tile uses, ``_RGB`` or ``_IMG``.
        rgb: Path to the RGB ``.h5``.
        ndsm: Path to the AGL (nDSM) ``.h5``.
        labels: Path to the CLS (semantic label) ``.h5``.
    """

    stem: str
    city: str
    split: str
    variant: str
    rgb: Path
    ndsm: Path
    labels: Path


@dataclass
class TileRecord:
    """Manifest entry for one converted tile."""

    payload: dict[str, Any] = field(default_factory=dict)


def _read_h5(path: Path) -> np.ndarray:
    """Read the single ``image`` dataset from a GAMUS ``.h5`` file.

    Args:
        path: File to read.

    Returns:
        The array as stored, with its original dtype.

    Raises:
        ConversionError: If the file cannot be opened, or does not have the
            expected single ``image`` dataset.
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment failure
        raise ConversionError(
            "h5py is required to read GAMUS files. Install the tool "
            "dependencies: pip install -r requirements-tools.txt"
        ) from exc

    try:
        with h5py.File(path, "r") as handle:
            if H5_DATASET_KEY not in handle:
                raise ConversionError(
                    f"{path.name} has no '{H5_DATASET_KEY}' dataset "
                    f"(found: {list(handle.keys())}). This is not a GAMUS tile "
                    "in the expected layout."
                )
            return handle[H5_DATASET_KEY][()]
    except OSError as exc:
        raise ConversionError(f"{path} could not be read as HDF5: {exc}") from exc


def _split_stem(rgb_path: Path) -> tuple[str, str]:
    """Split an RGB filename into its stem and modality suffix.

    Args:
        rgb_path: Path whose name ends in one of :data:`RGB_SUFFIXES`.

    Returns:
        ``(stem, variant)``, e.g. ``("NYC_22835", "_IMG")``.

    Raises:
        ConversionError: If the filename uses an unrecognised suffix. GAMUS
            spells this two different ways depending on city, so an unexpected
            third spelling means an assumption here has broken.
    """
    name = rgb_path.stem
    for suffix in RGB_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    raise ConversionError(
        f"{rgb_path.name}: unrecognised RGB filename variant. Expected a name "
        f"ending in one of {', '.join(RGB_SUFFIXES)} (GAMUS uses '_RGB' for DC "
        "and PHL tiles and '_IMG' for NYC tiles). Refusing to guess which "
        "modality this file holds."
    )


def discover_triplets(root: Path, splits: tuple[str, ...] | None = None) -> list[TileTriplet]:
    """Find complete RGB/nDSM/label triplets under a GAMUS root.

    Supports both the published layout (``images/``, ``heights/``, ``classes/``
    each split into ``train``/``val``/``test``) and a flat directory of ``.h5``
    files, which is what a partial download or a test fixture looks like.

    Args:
        root: GAMUS root directory, or a flat directory of ``.h5`` files.
        splits: Restrict to these splits. ``None`` means all present.

    Returns:
        Triplets in sorted order.

    Raises:
        ConversionError: If the directory does not exist, or a tile's nDSM or
            label counterpart is missing.
    """
    if not root.is_dir():
        raise ConversionError(f"Input directory does not exist: {root}")

    structured = (root / "images").is_dir()
    triplets: list[TileTriplet] = []

    def add(rgb: Path, ndsm_dir: Path, labels_dir: Path, split: str) -> None:
        """Resolve one RGB file's counterparts and record the triplet."""
        stem, variant = _split_stem(rgb)
        ndsm = ndsm_dir / f"{stem}_AGL.h5"
        labels = labels_dir / f"{stem}_CLS.h5"
        for kind, path in (("nDSM", ndsm), ("label", labels)):
            if not path.is_file():
                raise ConversionError(
                    f"{rgb.name}: its {kind} counterpart is missing "
                    f"(expected {path}). GAMUS tiles are only usable as "
                    "complete triplets."
                )
        triplets.append(
            TileTriplet(stem=stem, city=stem.split("_")[0], split=split,
                        variant=variant, rgb=rgb, ndsm=ndsm, labels=labels)
        )

    if structured:
        for split_dir in sorted((root / "images").iterdir()):
            if not split_dir.is_dir():
                continue
            split = split_dir.name
            if splits and split not in splits:
                continue
            for rgb in sorted(split_dir.glob("*.h5")):
                add(rgb, root / "heights" / split, root / "classes" / split, split)
    else:
        for rgb in sorted(root.glob("*.h5")):
            if not any(rgb.stem.endswith(s) for s in RGB_SUFFIXES):
                continue
            add(rgb, root, root, "unknown")

    return triplets


def _label_array(raw: np.ndarray, path: Path) -> tuple[np.ndarray, list[str]]:
    """Normalise a CLS raster to ``uint8``, rejecting unexpected encodings.

    GAMUS stores the same six-class label set as ``float32`` for DC tiles and
    ``uint8`` for NYC and PHL. Both are accepted and normalised; anything else
    means the dataset has changed and is raised rather than coerced.

    Args:
        raw: Label array as stored.
        path: Source path, for messages.

    Returns:
        ``(uint8 labels, conversion notes)``.

    Raises:
        ConversionError: If the dtype is unexpected, the values are not whole
            numbers, or a value falls outside the known label set.
    """
    notes: list[str] = []
    dtype = str(raw.dtype)
    if dtype not in ALLOWED_LABEL_DTYPES:
        raise ConversionError(
            f"{path.name}: unexpected label dtype {dtype}. GAMUS stores labels "
            f"as one of {', '.join(ALLOWED_LABEL_DTYPES)} (float32 for DC, "
            "uint8 for NYC and PHL). Refusing to cast an unknown encoding."
        )

    if dtype == "float32":
        if not np.array_equal(raw, np.round(raw)):
            raise ConversionError(
                f"{path.name}: float32 labels contain non-integer values, so "
                "they cannot be class indices. Refusing to round them."
            )
        notes.append("labels cast float32 -> uint8 (values verified integral)")

    values = np.unique(raw).astype(int)
    unknown = sorted(set(values.tolist()) - set(GAMUS_CLASSES))
    if unknown:
        raise ConversionError(
            f"{path.name}: label values {unknown} are outside the known GAMUS "
            f"set {sorted(GAMUS_CLASSES)}. Refusing to convert an unrecognised "
            "label encoding."
        )
    return raw.astype(np.uint8), notes


def convert_tile(triplet: TileTriplet, output_dir: Path) -> dict[str, Any]:
    """Convert one GAMUS triplet and return its manifest record.

    Args:
        triplet: The tile to convert.
        output_dir: Directory for the outputs; created if missing.

    Returns:
        A JSON-serialisable manifest record.

    Raises:
        ConversionError: If any file is malformed, the three rasters disagree
            on shape, or an encoding is unrecognised.
    """
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    conversions: list[str] = []

    rgb = _read_h5(triplet.rgb)
    ndsm = _read_h5(triplet.ndsm)
    labels_raw = _read_h5(triplet.labels)

    if rgb.ndim != EXPECTED_RGB_NDIM or rgb.shape[2] != 3:
        raise ConversionError(
            f"{triplet.rgb.name}: expected an (H, W, 3) RGB array, got shape "
            f"{rgb.shape}."
        )
    if ndsm.ndim != EXPECTED_MASK_NDIM or labels_raw.ndim != EXPECTED_MASK_NDIM:
        raise ConversionError(
            f"{triplet.stem}: nDSM and label rasters must be 2-D, got "
            f"{ndsm.shape} and {labels_raw.shape}."
        )
    if rgb.shape[:2] != ndsm.shape or ndsm.shape != labels_raw.shape:
        raise ConversionError(
            f"{triplet.stem}: the three rasters disagree on shape "
            f"(RGB {rgb.shape[:2]}, nDSM {ndsm.shape}, labels "
            f"{labels_raw.shape}). They must be co-registered pixel for pixel."
        )

    if rgb.dtype != np.uint8:
        raise ConversionError(
            f"{triplet.rgb.name}: expected uint8 RGB, got {rgb.dtype}. "
            "Refusing to rescale imagery of an unexpected depth."
        )

    labels, label_notes = _label_array(labels_raw, triplet.labels)
    conversions.extend(label_notes)

    # nDSM stays float32 metres. No clipping, no offset, no quantisation: it is
    # the ground truth every Stage 2 number will be measured against.
    ndsm32 = ndsm.astype(np.float32)
    if str(ndsm.dtype) != "float32":
        conversions.append(f"nDSM cast {ndsm.dtype} -> float32 (values unchanged)")

    rgb_path = output_dir / f"{triplet.stem}.png"
    ndsm_path = output_dir / f"{triplet.stem}_ndsm.npy"
    labels_path = output_dir / f"{triplet.stem}_labels.npy"

    Image.fromarray(rgb, mode="RGB").save(rgb_path, format="PNG", optimize=True)
    conversions.append("RGB written as PNG (no CRS: GAMUS tiles are not georeferenced)")
    np.save(ndsm_path, ndsm32)
    np.save(labels_path, labels)

    negatives = int((ndsm32 < 0).sum())
    present = sorted(int(v) for v in np.unique(labels))

    return {
        "stem": triplet.stem,
        "city": triplet.city,
        "split": triplet.split,
        "filename_variant": triplet.variant,
        "source": {
            "rgb_h5": str(triplet.rgb),
            "ndsm_h5": str(triplet.ndsm),
            "labels_h5": str(triplet.labels),
        },
        "shape": {"height": int(rgb.shape[0]), "width": int(rgb.shape[1])},
        "original_dtypes": {
            "rgb": str(rgb.dtype),
            "ndsm": str(ndsm.dtype),
            "labels": str(labels_raw.dtype),
        },
        "outputs": {
            "rgb_png": str(rgb_path),
            "ndsm_npy": str(ndsm_path),
            "labels_npy": str(labels_path),
        },
        "conversions": conversions,
        "ndsm_statistics": {
            "units": "metres above ground (nDSM = DSM - DTM)",
            "dtype": "float32",
            "min": float(ndsm32.min()),
            "max": float(ndsm32.max()),
            "mean": float(ndsm32.mean()),
        },
        # The flag the validation harness needs in order to stratify: PHL
        # appears clipped at 0 while DC/NYC are not, so pooling them may mix
        # two different ground-truth conventions.
        "has_negative_values": bool(negatives > 0),
        "negative_pixel_count": negatives,
        "negative_fraction": float(negatives / ndsm32.size),
        "zero_fraction": float((ndsm32 == 0).sum() / ndsm32.size),
        # Floor diagnostics. A large share of pixels sitting at exactly the
        # tile minimum is the signature of a clip or a fill value rather than
        # real terrain -- DC tiles reach 81% at exactly -5.000 m. The
        # validation harness needs this to decide what to mask.
        "ndsm_floor": {
            "min_value": float(ndsm32.min()),
            "fraction_at_min": float((ndsm32 == ndsm32.min()).sum() / ndsm32.size),
            "strictly_positive": bool((ndsm32 > 0).all()),
        },
        "label_values_present": present,
        "label_names_present": [GAMUS_CLASSES[v] for v in present],
        "georeferencing": None,
        "georeferencing_note": (
            "GAMUS tiles carry no CRS or affine transform. None is written, "
            "deliberately: inventing one would let a relative result be "
            "mistaken for a georeferenced product downstream."
        ),
    }


def convert_all(
    root: Path,
    output_dir: Path,
    splits: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Convert every discovered triplet and build the manifest.

    Args:
        root: GAMUS root or flat directory.
        output_dir: Destination directory.
        splits: Restrict to these splits.
        limit: Stop after this many tiles.

    Returns:
        The manifest as a JSON-serialisable mapping.

    Raises:
        ConversionError: If discovery fails or any tile is malformed.
    """
    triplets = discover_triplets(root, splits)
    if limit is not None:
        triplets = triplets[:limit]
    if not triplets:
        raise ConversionError(
            f"No GAMUS triplets found under {root}. Expected either the "
            "published layout (images/ heights/ classes/) or a flat directory "
            "of *_RGB.h5 / *_IMG.h5 files."
        )

    records: list[dict[str, Any]] = []
    for position, triplet in enumerate(triplets, start=1):
        logger.info("[%d/%d] %s (%s, %s)", position, len(triplets),
                    triplet.stem, triplet.city, triplet.split)
        records.append(convert_tile(triplet, output_dir))

    cities = sorted({r["city"] for r in records})
    with_negatives = [r["stem"] for r in records if r["has_negative_values"]]
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tool": "tools/gamus_convert.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "tile_count": len(records),
        "cities": cities,
        "splits": sorted({r["split"] for r in records}),
        "class_map": {str(k): v for k, v in GAMUS_CLASSES.items()},
        "nodata_note": NODATA_NOTE,
        "georeferencing_note": (
            "No CRS is written for any tile. GAMUS is not georeferenced."
        ),
        "tiles_with_negative_ndsm": with_negatives,
        "tiles": records,
    }


def _iter_manifest_paths(manifest: dict[str, Any]) -> Iterator[str]:
    """Yield every output path in a manifest, for callers that verify a run."""
    for record in manifest.get("tiles", []):
        yield from record.get("outputs", {}).values()


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="gamus_convert.py",
        description=(
            "Convert GAMUS HDF5 tiles to PNG (RGB) plus float32 .npy (nDSM) "
            "and uint8 .npy (semantic labels), with a provenance manifest. "
            "No CRS is written: GAMUS tiles are not georeferenced."
        ),
    )
    parser.add_argument("--input", required=True, metavar="DIR",
                        help="GAMUS root (images/ heights/ classes/) or a flat "
                             "directory of .h5 files.")
    parser.add_argument("--output-dir", required=True, metavar="DIR",
                        help="Destination for converted tiles and the manifest.")
    parser.add_argument("--splits", nargs="+", default=None,
                        choices=("train", "val", "test"),
                        help="Restrict to these splits (default: all present).")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="Convert at most N tiles.")
    parser.add_argument("--manifest-name", default="MANIFEST.json", metavar="FILE",
                        help="Manifest filename inside --output-dir.")
    parser.add_argument("--log-level", default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the converter.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``2`` on a conversion error.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)-7s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    output_dir = Path(args.output_dir).expanduser()
    try:
        manifest = convert_all(
            Path(args.input).expanduser(), output_dir,
            tuple(args.splits) if args.splits else None, args.limit,
        )
    except ConversionError as exc:
        logger.error("Conversion failed: %s", exc)
        return 2

    manifest_path = output_dir / args.manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Converted %d tile(s) from %s; manifest -> %s",
                manifest["tile_count"], ", ".join(manifest["cities"]), manifest_path)
    if manifest["tiles_with_negative_ndsm"]:
        logger.warning(
            "%d tile(s) contain negative nDSM values. See the manifest's "
            "nodata_note before pooling metrics across cities.",
            len(manifest["tiles_with_negative_ndsm"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
