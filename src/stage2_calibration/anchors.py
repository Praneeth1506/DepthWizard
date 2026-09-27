"""Selecting sparse ground-control points, and keeping them out of the score.

This module carries the single most important correctness property in Stage 2
evaluation: **the pixels used to fit the transform must never be scored**. A
pixel that helped choose the coefficients is trivially well predicted by them,
so including it inflates the result by construction. With 5 anchors on a
million-pixel tile the effect is negligible; the danger is that the same code
path is used with dense anchors, where it would silently manufacture an
excellent number.

So anchor selection always returns an explicit boolean mask of the pixels it
used, the evaluation path subtracts that mask, and a test asserts the two sets
never intersect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .errors import InsufficientAnchorsError

__all__ = ["AnchorSet", "sample_anchors", "AnchorStrategy", "STRATEGIES"]

AnchorStrategy = Literal["random", "stratified", "grid"]

#: Selection strategies. Which one is used changes the answer: purely random
#: points cluster by chance, and a clustered sample of 5 GCPs can describe one
#: corner of a scene rather than the scene.
STRATEGIES: tuple[str, ...] = ("random", "stratified", "grid")


@dataclass(frozen=True)
class AnchorSet:
    """The anchor pixels chosen for one tile.

    Attributes:
        rows: Row index of each anchor.
        cols: Column index of each anchor.
        mask: Boolean array, ``True`` exactly at the anchor pixels. This is
            what the evaluation subtracts, and what the disjointness test
            checks.
        strategy: Strategy used.
        requested: Anchors asked for.
        eligible_pixels: Pixels that were available to sample from.
        seed: Seed used, so a selection can be reproduced exactly.
    """

    rows: np.ndarray
    cols: np.ndarray
    mask: np.ndarray
    strategy: str
    requested: int
    eligible_pixels: int
    seed: int

    def __len__(self) -> int:
        """Number of anchors actually selected."""
        return int(self.rows.size)

    def values(self, array: np.ndarray) -> np.ndarray:
        """Sample an array at the anchor positions.

        Args:
            array: Any array whose first two axes are the tile grid.

        Returns:
            The values at the anchor pixels, in selection order.
        """
        return array[self.rows, self.cols]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description (without the mask)."""
        return {
            "strategy": self.strategy,
            "requested": self.requested,
            "selected": len(self),
            "eligible_pixels": self.eligible_pixels,
            "seed": self.seed,
        }


def _stratified_indices(
    eligible: np.ndarray, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Pick anchors spread across a coarse grid of cells.

    The tile is divided into roughly ``count`` cells and one eligible pixel is
    drawn from each non-empty cell. This is what stops five "random" GCPs from
    all landing in the same neighbourhood.

    Args:
        eligible: Boolean mask of pixels that may be sampled.
        count: Number of anchors wanted.
        rng: Seeded generator.

    Returns:
        ``(rows, cols)`` of the selected pixels.
    """
    height, width = eligible.shape
    side = max(1, int(np.ceil(np.sqrt(count))))
    row_edges = np.linspace(0, height, side + 1).astype(int)
    col_edges = np.linspace(0, width, side + 1).astype(int)

    cells = [
        (r0, r1, c0, c1)
        for r0, r1 in zip(row_edges[:-1], row_edges[1:], strict=True)
        for c0, c1 in zip(col_edges[:-1], col_edges[1:], strict=True)
    ]
    rng.shuffle(cells)  # so that count < cell-count does not bias to top-left

    rows: list[int] = []
    cols: list[int] = []
    for r0, r1, c0, c1 in cells:
        if len(rows) >= count:
            break
        block = eligible[r0:r1, c0:c1]
        local = np.flatnonzero(block.ravel())
        if local.size == 0:
            continue
        pick = int(rng.choice(local))
        rows.append(r0 + pick // block.shape[1])
        cols.append(c0 + pick % block.shape[1])

    # Cells may be empty (masked fill); top up randomly from what is left.
    if len(rows) < count:
        chosen = np.zeros(eligible.shape, dtype=bool)
        if rows:
            chosen[np.asarray(rows), np.asarray(cols)] = True
        remaining = np.flatnonzero((eligible & ~chosen).ravel())
        if remaining.size:
            extra = rng.choice(
                remaining, size=min(count - len(rows), remaining.size), replace=False
            )
            rows.extend((extra // width).tolist())
            cols.extend((extra % width).tolist())

    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def _grid_indices(
    eligible: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick anchors on a regular lattice, snapping to the nearest eligible pixel.

    Deterministic, and the most favourable realistic layout: a survey crew
    placing control points evenly rather than where it happens to be easy.

    Args:
        eligible: Boolean mask of pixels that may be sampled.
        count: Number of anchors wanted.

    Returns:
        ``(rows, cols)`` of the selected pixels.
    """
    height, width = eligible.shape
    side = max(1, int(np.ceil(np.sqrt(count))))
    rows: list[int] = []
    cols: list[int] = []
    taken = np.zeros(eligible.shape, dtype=bool)
    for i in range(side):
        for j in range(side):
            if len(rows) >= count:
                break
            r = int((i + 0.5) * height / side)
            c = int((j + 0.5) * width / side)
            if eligible[r, c] and not taken[r, c]:
                rows.append(r)
                cols.append(c)
                taken[r, c] = True
                continue
            # Snap outwards to the nearest eligible pixel in a small window.
            found = False
            for radius in (8, 32, 128):
                r0, r1 = max(0, r - radius), min(height, r + radius + 1)
                c0, c1 = max(0, c - radius), min(width, c + radius + 1)
                block = eligible[r0:r1, c0:c1] & ~taken[r0:r1, c0:c1]
                local = np.flatnonzero(block.ravel())
                if local.size:
                    pick = int(local[local.size // 2])
                    rr = r0 + pick // block.shape[1]
                    cc = c0 + pick % block.shape[1]
                    rows.append(rr)
                    cols.append(cc)
                    taken[rr, cc] = True
                    found = True
                    break
            if not found:
                continue
    return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)


def sample_anchors(
    eligible: np.ndarray,
    count: int,
    strategy: AnchorStrategy = "stratified",
    seed: int = 0,
) -> AnchorSet:
    """Choose ``count`` anchor pixels from the eligible region.

    Args:
        eligible: Boolean mask, ``True`` where a pixel may be used as an
            anchor. Callers must exclude masked fill here: an anchor sampled
            on a DC ``-5.000`` fill pixel would poison the whole fit, and one
            bad point out of five is catastrophic.
        count: Number of anchors wanted.
        strategy: ``"random"``, ``"stratified"`` or ``"grid"``.
        seed: Seed for the random strategies, recorded for reproducibility.

    Returns:
        The selected :class:`AnchorSet`.

    Raises:
        ValueError: If ``count`` is not positive or the strategy is unknown.
        InsufficientAnchorsError: If the eligible region has fewer pixels than
            requested.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}.")
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown anchor strategy {strategy!r}; available: {', '.join(STRATEGIES)}."
        )

    available = int(eligible.sum())
    if available < count:
        raise InsufficientAnchorsError(
            f"Only {available} eligible pixel(s) available but {count} anchors "
            "were requested.",
            "Lower the anchor count, or check whether masking has rejected "
            "most of this tile as fill.",
        )

    rng = np.random.default_rng(seed)
    if strategy == "random":
        flat = rng.choice(np.flatnonzero(eligible.ravel()), size=count, replace=False)
        rows = flat // eligible.shape[1]
        cols = flat % eligible.shape[1]
    elif strategy == "stratified":
        rows, cols = _stratified_indices(eligible, count, rng)
    else:
        rows, cols = _grid_indices(eligible, count)

    mask = np.zeros(eligible.shape, dtype=bool)
    mask[rows, cols] = True
    # Guaranteed by construction, but asserted because the whole evaluation
    # rests on anchors being a subset of the eligible region.
    assert not (mask & ~eligible).any(), "anchor selected outside the eligible region"

    return AnchorSet(
        rows=rows, cols=cols, mask=mask, strategy=strategy,
        requested=count, eligible_pixels=available, seed=seed,
    )
