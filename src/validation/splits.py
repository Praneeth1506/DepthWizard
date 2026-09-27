"""Frozen evaluation splits.

Numbers are only comparable across sessions if the tiles behind them are fixed.
GAMUS ships its own ``train``/``val``/``test`` directories, but they matched
neither the paper nor the dataset card, and **NYC is absent from validation
entirely** -- so model selection on the shipped split would tune on DC and PHL
and then be tested on a set that is 35% NYC.

This module builds a split once, from an explicit and deterministic rule,
writes it to disk with its rationale, and reads it back. Nothing re-derives a
split at evaluation time.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import SplitError

__all__ = ["EvalSplits", "build_splits", "load_splits", "SPLIT_SCHEMA_VERSION"]

SPLIT_SCHEMA_VERSION = "1.0"

#: Recorded in the split file. Adjacent GAMUS tiles overlap in content, so a
#: tile-level split cannot fully prevent leakage between train and val.
LEAKAGE_CAVEAT: str = (
    "Tiles are split individually, not in geographic blocks. GAMUS tiles from "
    "one city are spatially adjacent, so neighbouring tiles share context and "
    "a tile-level split leaks some information between train and val. This is "
    "acceptable for model selection but means val scores are optimistic "
    "relative to test, which comes from directories GAMUS separated itself. "
    "Report test numbers as the headline."
)


@dataclass(frozen=True)
class EvalSplits:
    """A fixed assignment of tile stems to splits.

    Attributes:
        splits: Split name to sorted tile stems.
        rule: Human-readable description of how the split was built.
        rationale: Why, in particular why validation was rebalanced.
        created_utc: When it was frozen.
        seed: Random seed used, for reproducibility.
        source: Where the tile listing came from.
        caveats: Known limitations that travel with the split.
    """

    splits: dict[str, list[str]]
    rule: str
    rationale: str
    created_utc: str
    seed: int
    source: str
    caveats: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Reject a split whose members overlap or repeat.

        Raises:
            SplitError: If a stem appears in more than one split, or twice in
                one split. Either would silently invalidate every number.
        """
        seen: dict[str, str] = {}
        for name, stems in self.splits.items():
            counts = Counter(stems)
            duplicates = [s for s, c in counts.items() if c > 1]
            if duplicates:
                raise SplitError(
                    f"Split '{name}' lists {len(duplicates)} tile(s) more than "
                    f"once, e.g. {duplicates[:3]}."
                )
            for stem in stems:
                if stem in seen:
                    raise SplitError(
                        f"Tile {stem} appears in both '{seen[stem]}' and "
                        f"'{name}'. Splits must be disjoint."
                    )
                seen[stem] = name

    def stems(self, split: str) -> list[str]:
        """Return the tile stems for one split.

        Args:
            split: Split name.

        Returns:
            Sorted stems.

        Raises:
            SplitError: If the split is not defined.
        """
        if split not in self.splits:
            raise SplitError(
                f"Unknown split '{split}'. Available: "
                f"{', '.join(sorted(self.splits))}."
            )
        return list(self.splits[split])

    def city_counts(self, split: str) -> dict[str, int]:
        """Return the number of tiles per city in one split."""
        return dict(Counter(stem.split("_")[0] for stem in self.stems(split)))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form, including derived counts."""
        return {
            "schema_version": SPLIT_SCHEMA_VERSION,
            "created_utc": self.created_utc,
            "rule": self.rule,
            "rationale": self.rationale,
            "seed": self.seed,
            "source": self.source,
            "caveats": self.caveats,
            "counts": {name: len(stems) for name, stems in self.splits.items()},
            "city_counts": {
                name: self.city_counts(name) for name in sorted(self.splits)
            },
            "splits": {name: sorted(stems) for name, stems in self.splits.items()},
        }

    def save(self, path: str | Path) -> Path:
        """Write the split to disk.

        Args:
            path: Destination JSON path.

        Returns:
            The path written.
        """
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return destination


def build_splits(
    listing: Sequence[tuple[str, str]],
    seed: int = 42,
    source: str = "GAMUS heights/ directory listing",
) -> EvalSplits:
    """Build the frozen split from GAMUS's own directory assignment.

    The rule, stated plainly so it can be argued with:

    1. Start from GAMUS's own ``train``/``val``/``test`` directories, because
       its ``test`` set is the closest thing to an independent held-out set and
       reusing it keeps our numbers comparable to anyone else's.
    2. **Move a deterministic sample of NYC tiles from train into val**, because
       GAMUS's val contains no NYC at all while its test is about 35% NYC.
       Selecting a model on a validation set missing a third of the test
       distribution is how a model gets chosen that is quietly bad at NYC.
    3. Size that sample so NYC gets the *same validation rate the other two
       cities already have* -- the mean of DC's and PHL's val:(train+val)
       ratios. That is a defensible number rather than a round one, and it
       leaves the existing DC and PHL assignments untouched.

    Args:
        listing: ``(split, stem)`` pairs for every tile in the dataset.
        seed: Seed for the deterministic NYC sample.
        source: Provenance string recorded in the file.

    Returns:
        The frozen :class:`EvalSplits`.

    Raises:
        SplitError: If the listing is empty or has no ``train`` tiles.
    """
    import random

    by_split: dict[str, list[str]] = {}
    for split, stem in listing:
        by_split.setdefault(split, []).append(stem)
    if not by_split.get("train"):
        raise SplitError("Tile listing contains no 'train' tiles.")

    train = sorted(set(by_split.get("train", [])))
    val = sorted(set(by_split.get("val", [])))
    test = sorted(set(by_split.get("test", [])))

    def city_of(stem: str) -> str:
        """City prefix of a tile stem."""
        return stem.split("_")[0]

    train_counts = Counter(city_of(s) for s in train)
    val_counts = Counter(city_of(s) for s in val)

    rates = []
    for city in sorted(set(train_counts) | set(val_counts)):
        total = train_counts[city] + val_counts[city]
        if total and val_counts[city]:
            rates.append(val_counts[city] / total)
    target_rate = sum(rates) / len(rates) if rates else 0.0

    moved: list[str] = []
    missing_from_val = [c for c in train_counts if val_counts.get(c, 0) == 0]
    for city in sorted(missing_from_val):
        candidates = sorted(s for s in train if city_of(s) == city)
        wanted = int(round(target_rate * len(candidates)))
        if wanted <= 0:
            continue
        rng = random.Random(f"{seed}-{city}")
        moved.extend(rng.sample(candidates, min(wanted, len(candidates))))

    moved_set = set(moved)
    train = [s for s in train if s not in moved_set]
    val = sorted(val + sorted(moved_set))

    rule = (
        "GAMUS directory assignment, with validation rebalanced: cities absent "
        f"from val receive a deterministic sample of their train tiles at the "
        f"mean val rate of the cities that already had one ({target_rate:.4f}), "
        f"seeded per city with '{seed}-<city>'."
    )
    rationale = (
        f"GAMUS ships no NYC tiles in val, while its test set is "
        f"{Counter(city_of(s) for s in test).get('NYC', 0)} of {len(test)} NYC. "
        f"Selecting a model on that val set would tune on DC and PHL only. "
        f"{len(moved)} tile(s) were moved from train to val to fix this; DC and "
        "PHL assignments are untouched."
    )

    return EvalSplits(
        splits={"train": sorted(train), "val": val, "test": test},
        rule=rule,
        rationale=rationale,
        created_utc=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        source=source,
        caveats=[
            LEAKAGE_CAVEAT,
            "GAMUS's own published counts disagree with its paper and dataset "
            "card. These splits are built from the files that actually exist "
            "in the HuggingFace repo, not from any published table.",
        ],
    )


def load_splits(path: str | Path) -> EvalSplits:
    """Read a frozen split file.

    Args:
        path: Path to a split JSON written by :meth:`EvalSplits.save`.

    Returns:
        The parsed splits.

    Raises:
        SplitError: If the file is missing, malformed, or fails the disjointness
            check.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise SplitError(
            f"Evaluation split file not found: {source}",
            "Generate it once with: python -m validation.splits --help, or "
            "point --splits at the frozen file in configs/.",
        )
    try:
        payload: Mapping[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SplitError(f"Split file {source} is not valid JSON: {exc}") from exc

    if "splits" not in payload:
        raise SplitError(f"Split file {source} has no 'splits' key.")

    return EvalSplits(
        splits={k: list(v) for k, v in payload["splits"].items()},
        rule=payload.get("rule", ""),
        rationale=payload.get("rationale", ""),
        created_utc=payload.get("created_utc", ""),
        seed=int(payload.get("seed", 0)),
        source=payload.get("source", str(source)),
        caveats=list(payload.get("caveats", [])),
    )
