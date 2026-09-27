"""Loading converted GAMUS ground truth for evaluation.

Reads what ``tools/gamus_convert.py`` writes: a float32 nDSM ``.npy`` in
metres, a uint8 label ``.npy``, and a MANIFEST recording where each came from.
The harness never touches the original HDF5, so the conversion stays the single
provenance chokepoint between GAMUS and any number we report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import TileNotFoundError, ValidationError

__all__ = ["GroundTruthTile", "GamusGroundTruth", "GAMUS_CLASS_NAMES"]

#: Label index to name. 1-indexed, with 0 reserved for unlabeled. Duplicated
#: from the converter rather than imported, because ``tools/`` is not a runtime
#: dependency of ``src/``; the two are kept in step by a test.
GAMUS_CLASS_NAMES: dict[int, str] = {
    0: "unlabeled",
    1: "ground",
    2: "low-vegetation",
    3: "building",
    4: "water",
    5: "road",
    6: "tree",
}


@dataclass(frozen=True)
class GroundTruthTile:
    """One tile's ground truth plus the provenance needed to trust it.

    Attributes:
        stem: Tile identifier, e.g. ``DC_01_25``.
        city: ``DC``, ``NYC`` or ``PHL``.
        split: The split this tile belongs to.
        ndsm: Float32 heights in **metres above ground** (nDSM = DSM - DTM).
            Not a DSM: the two must not be conflated.
        labels: uint8 semantic labels, 1-indexed, 0 = unlabeled.
        manifest_record: The converter's record for this tile, or ``None``.
    """

    stem: str
    city: str
    split: str
    ndsm: np.ndarray
    labels: np.ndarray
    manifest_record: dict[str, Any] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the tile."""
        return (int(self.ndsm.shape[0]), int(self.ndsm.shape[1]))


class GamusGroundTruth:
    """Directory of converted GAMUS tiles, indexed by stem.

    Recently loaded tiles are cached so that fitting a baseline and then
    scoring does not read the same arrays twice.

    Args:
        root: Directory produced by ``tools/gamus_convert.py``.
        manifest_name: Manifest filename inside ``root``.

    Raises:
        ValidationError: If the directory does not exist.
    """

    #: Tiles held in memory at once. Each is ~8 MB at 1024x1024 float32.
    _CACHE_SIZE = 8

    def __init__(self, root: str | Path, manifest_name: str = "MANIFEST.json") -> None:
        """Index the directory and load the manifest if one is present."""
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise ValidationError(
                f"Ground-truth directory does not exist: {self.root}",
                "Convert GAMUS tiles first: python tools/gamus_convert.py "
                "--input <GAMUS> --output-dir <dir>",
            )
        self.manifest_path = self.root / manifest_name
        self.manifest: dict[str, Any] | None = None
        self._records: dict[str, dict[str, Any]] = {}
        if self.manifest_path.is_file():
            try:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"Manifest {self.manifest_path} is not valid JSON: {exc}"
                ) from exc
            self._records = {r["stem"]: r for r in self.manifest.get("tiles", [])}
        # Small instance-level cache. Deliberately not functools.lru_cache,
        # which on a method keeps the instance itself alive for the life of the
        # cache -- with 8,724 tiles of ground truth that is a real leak.
        self._cache: dict[str, GroundTruthTile] = {}
        self._cache_order: list[str] = []

    def available(self) -> list[str]:
        """Return the stems that have both an nDSM and a label array on disk."""
        stems = []
        for ndsm in sorted(self.root.glob("*_ndsm.npy")):
            stem = ndsm.name[: -len("_ndsm.npy")]
            if (self.root / f"{stem}_labels.npy").is_file():
                stems.append(stem)
        return stems

    def load(self, stem: str) -> GroundTruthTile:
        """Load one tile's ground truth.

        Args:
            stem: Tile identifier, e.g. ``DC_01_25``.

        Returns:
            The loaded tile.

        Raises:
            TileNotFoundError: If either array is missing.
            ValidationError: If the arrays disagree on shape or dtype.
        """
        if stem in self._cache:
            return self._cache[stem]

        ndsm_path = self.root / f"{stem}_ndsm.npy"
        labels_path = self.root / f"{stem}_labels.npy"
        for path in (ndsm_path, labels_path):
            if not path.is_file():
                raise TileNotFoundError(
                    f"Ground truth for {stem} is missing: {path}",
                    "Run tools/gamus_convert.py over the GAMUS tile that "
                    "produces it, or drop this tile from the evaluation split.",
                )

        ndsm = np.load(ndsm_path)
        labels = np.load(labels_path)
        if ndsm.shape != labels.shape:
            raise ValidationError(
                f"{stem}: nDSM shape {ndsm.shape} does not match labels "
                f"{labels.shape}. The converter guarantees co-registration, so "
                "these files are from different runs."
            )
        if ndsm.dtype != np.float32:
            raise ValidationError(
                f"{stem}: nDSM must be float32 metres, got {ndsm.dtype}. "
                "Ground truth must never be quantised."
            )

        record = self._records.get(stem)
        tile = GroundTruthTile(
            stem=stem,
            city=(record or {}).get("city", stem.split("_")[0]),
            split=(record or {}).get("split", "unknown"),
            ndsm=ndsm,
            labels=labels,
            manifest_record=record,
        )
        self._cache[stem] = tile
        self._cache_order.append(stem)
        while len(self._cache_order) > self._CACHE_SIZE:
            self._cache.pop(self._cache_order.pop(0), None)
        return tile
