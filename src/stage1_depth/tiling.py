"""Tile planning and feathered stitching for images larger than the model input.

This module is deliberately free of any dependency on ``torch``,
``transformers``, or a loaded checkpoint: every function here operates on plain
NumPy arrays. That is what makes the geometry testable in milliseconds with
dummy data (see ``tests/test_tiling.py``), which matters because tiling bugs
produce subtly wrong elevation over the whole scene rather than a loud crash.

Two things happen on stitch, and only the second one is what most tiling code
does:

1. **Value-frame alignment.** Depth Anything V2 predicts *relative* depth:
   each forward pass is correct only up to its own arbitrary transform. Two
   neighbouring tiles of the same terrain therefore disagree about the numeric
   value of the very same rooftop, and blending them without reconciling that
   leaves a smooth but geometrically wrong ramp across every seam.

   :class:`FeatheredStitcher` reconciles them with **one additive offset per
   tile and no scale at all**, solved globally over every overlap at once by
   :func:`solve_tile_offsets`. The absence of a scale is the whole point. An
   earlier version fitted ``scale, shift`` per tile against already-placed
   neighbours, and it was measurably *worse than doing nothing* on real
   imagery: ordinary least squares returns ``r * sd_ref / sd_src``, real
   neighbouring predictions agree at ``|r|`` well under 1 and often
   negatively, so the fitted scale is attenuated toward zero and arbitrarily
   signed. On a real 9-tile scene it inverted 6 of 9 tiles. The synthetic
   tests endorsing it could not fail, because they built every tile as an
   exact affine function of one truth image — ``|r| = 1.000000`` on all 38
   pairs. See ``docs/PROJECT_CONTEXT.md`` §4.7 for the measurements, and
   ``tests/test_tiling.py`` for tests that assert their own overlaps
   genuinely disagree.

2. **Feathered blending.** Each tile carries a weight mask that tapers across
   the overlap band, so contributions cross-fade instead of stepping. Weights
   are accumulated alongside values and divided out at the end, which handles
   two-tile edges and four-tile corners with the same code path. Note this is
   *not* the same as averaging the overlap: an equal-weight average leaves a
   visible discontinuity in the derivative at the overlap boundary, which shows
   up as a ridge in the rendered mesh in Stage 3.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .logging_utils import get_logger

__all__ = [
    "Tile",
    "TilePlan",
    "FeatheredStitcher",
    "OverlapOffset",
    "plan_tiles",
    "feather_weights",
    "fit_scale_shift",
    "overlap_offset",
    "solve_tile_offsets",
    "stitch_tiles",
]

logger = get_logger(__name__)

FeatherMode = Literal["cosine", "linear"]

#: Floor applied to blend weights so the normalising division is always safe,
#: even at an image corner where every ramp is near zero.
_WEIGHT_FLOOR: float = 1e-6

#: Minimum number of overlapping pixels required before a scale/shift fit is
#: trusted. Below this, a fit is dominated by noise and identity is safer.
_MIN_ALIGN_PIXELS: int = 64

#: Floor on the variance of an overlap's pointwise difference. Only two
#: predictions that agree *exactly* reach it, which happens with synthetic
#: tiles cut from one surface and essentially never with real ones.
_MIN_OFFSET_VARIANCE: float = 1e-12

#: Largest ratio between the most and least confident overlap weights. A pair
#: whose two predictions agree almost exactly earns an enormous inverse-variance
#: weight; without a cap it becomes a hard constraint that silences every other
#: pair and leaves the normal equations badly conditioned.
_MAX_WEIGHT_RATIO: float = 1e6


@dataclass(frozen=True)
class Tile:
    """One tile's placement in the source image.

    Bounds are half-open in NumPy convention: rows ``row0`` up to but excluding
    ``row1``.

    Attributes:
        index: Position of this tile in raster order within its plan.
        grid_row: Row index within the tile grid.
        grid_col: Column index within the tile grid.
        row0: First image row covered by the tile.
        row1: One past the last image row covered.
        col0: First image column covered.
        col1: One past the last image column covered.
    """

    index: int
    grid_row: int
    grid_col: int
    row0: int
    row1: int
    col0: int
    col1: int

    @property
    def height(self) -> int:
        """Tile height in pixels."""
        return self.row1 - self.row0

    @property
    def width(self) -> int:
        """Tile width in pixels."""
        return self.col1 - self.col0

    @property
    def slices(self) -> tuple[slice, slice]:
        """Row/column slice pair for indexing the full-size canvas."""
        return (slice(self.row0, self.row1), slice(self.col0, self.col1))

    def crop(self, array: np.ndarray) -> np.ndarray:
        """Return the view of ``array`` this tile covers.

        Args:
            array: Array whose first two axes are image rows and columns.

        Returns:
            A view (not a copy) of the tile's region.
        """
        rows, cols = self.slices
        return array[rows, cols]

    def to_dict(self) -> dict[str, int]:
        """Return a JSON-serialisable description for the metadata sidecar."""
        return {
            "index": self.index,
            "grid_row": self.grid_row,
            "grid_col": self.grid_col,
            "row0": self.row0,
            "row1": self.row1,
            "col0": self.col0,
            "col1": self.col1,
        }


@dataclass(frozen=True)
class TilePlan:
    """The complete set of tiles covering one image, plus the geometry used.

    Attributes:
        tiles: Tiles in raster order (top-to-bottom, left-to-right). Raster
            order matters: :class:`FeatheredStitcher` aligns each tile against
            already-written neighbours, so every tile after the first must have
            a predecessor sharing an overlap band.
        image_height: Source image height in pixels.
        image_width: Source image width in pixels.
        tile_height: Height of each tile (clamped to the image height).
        tile_width: Width of each tile (clamped to the image width).
        overlap: Nominal overlap in pixels requested for this plan.
        grid_rows: Number of tile rows.
        grid_cols: Number of tile columns.
    """

    tiles: tuple[Tile, ...]
    image_height: int
    image_width: int
    tile_height: int
    tile_width: int
    overlap: int
    grid_rows: int
    grid_cols: int

    @property
    def is_tiled(self) -> bool:
        """Whether the image needed more than one tile."""
        return len(self.tiles) > 1

    def __len__(self) -> int:
        """Return the number of tiles in the plan."""
        return len(self.tiles)

    def __iter__(self) -> Iterator[Tile]:
        """Iterate tiles in raster order."""
        return iter(self.tiles)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary for the metadata sidecar."""
        return {
            "is_tiled": self.is_tiled,
            "tile_count": len(self.tiles),
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "tile_height": self.tile_height,
            "tile_width": self.tile_width,
            "overlap": self.overlap,
            "image_height": self.image_height,
            "image_width": self.image_width,
        }


def _axis_offsets(extent: int, tile: int, stride: int) -> list[int]:
    """Compute tile start offsets along one axis.

    The final offset is snapped flush to the far edge so the last tile is a
    full-size tile that ends exactly at the image boundary. That gives the edge
    of the image a slightly larger overlap with its neighbour rather than a
    narrow runt tile, which would otherwise carry a poorly-conditioned
    scale/shift fit and a near-degenerate feather ramp.

    Args:
        extent: Image size along this axis.
        tile: Tile size along this axis (already clamped to ``extent``).
        stride: Step between consecutive offsets, ``tile - overlap``.

    Returns:
        Ascending, de-duplicated start offsets covering ``[0, extent)``.
    """
    if extent <= tile:
        return [0]
    offsets = list(range(0, extent - tile + 1, stride))
    if offsets[-1] + tile < extent:
        offsets.append(extent - tile)
    return offsets


def plan_tiles(
    image_height: int,
    image_width: int,
    max_tile_size: int,
    overlap: int,
) -> TilePlan:
    """Lay out overlapping tiles covering an image.

    Images that fit within ``max_tile_size`` in both dimensions yield a
    single-tile plan, so callers need no separate "is it big?" branch.

    Args:
        image_height: Source height in pixels.
        image_width: Source width in pixels.
        max_tile_size: Maximum tile edge length; also the tile size used when
            tiling is needed.
        overlap: Pixels of overlap between neighbouring tiles.

    Returns:
        A :class:`TilePlan` whose tiles fully cover the image.

    Raises:
        ValueError: If dimensions are non-positive, or if ``overlap`` is
            negative or not smaller than ``max_tile_size``.
    """
    if image_height <= 0 or image_width <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got {image_height}x{image_width}."
        )
    if max_tile_size <= 0:
        raise ValueError(f"max_tile_size must be positive, got {max_tile_size}.")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}.")
    if overlap >= max_tile_size:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than max_tile_size "
            f"({max_tile_size})."
        )

    tile_height = min(max_tile_size, image_height)
    tile_width = min(max_tile_size, image_width)
    stride = max_tile_size - overlap

    row_offsets = _axis_offsets(image_height, tile_height, stride)
    col_offsets = _axis_offsets(image_width, tile_width, stride)

    tiles: list[Tile] = []
    for grid_row, row0 in enumerate(row_offsets):
        for grid_col, col0 in enumerate(col_offsets):
            tiles.append(
                Tile(
                    index=len(tiles),
                    grid_row=grid_row,
                    grid_col=grid_col,
                    row0=row0,
                    row1=row0 + tile_height,
                    col0=col0,
                    col1=col0 + tile_width,
                )
            )

    return TilePlan(
        tiles=tuple(tiles),
        image_height=image_height,
        image_width=image_width,
        tile_height=tile_height,
        tile_width=tile_width,
        overlap=overlap,
        grid_rows=len(row_offsets),
        grid_cols=len(col_offsets),
    )


def _ramp(length: int, mode: FeatherMode) -> np.ndarray:
    """Build a monotonically increasing blend ramp of ``length`` samples.

    Samples are taken strictly inside ``(0, 1)`` so that no weight is ever
    exactly zero, which keeps the normalising division well-conditioned at
    image corners.

    Args:
        length: Number of samples, i.e. the width of the overlap band.
        mode: ``"cosine"`` for a raised-cosine (Hann) ramp, ``"linear"`` for a
            straight ramp.

    Returns:
        A float32 array of shape ``(length,)`` ascending from near 0 to near 1.

    Raises:
        ValueError: If ``mode`` is unrecognised.
    """
    if length <= 0:
        return np.ones((0,), dtype=np.float32)
    t = (np.arange(1, length + 1, dtype=np.float64)) / (length + 1)
    if mode == "linear":
        ramp = t
    elif mode == "cosine":
        # Complementary raised-cosine ramps sum exactly to 1, so a two-tile
        # overlap is a partition of unity before normalisation even runs.
        ramp = 0.5 - 0.5 * np.cos(np.pi * t)
    else:
        raise ValueError(f"Unknown feather mode {mode!r}.")
    return ramp.astype(np.float32)


def feather_weights(
    tile: Tile,
    plan: TilePlan,
    mode: FeatherMode = "cosine",
) -> np.ndarray:
    """Build the blend weight mask for one tile.

    The mask tapers on each of the tile's four edges over ``plan.overlap``
    pixels, *except* on edges that coincide with the image boundary: there is
    nothing to cross-fade into there, so those edges stay at full weight. This
    is why the result depends on the plan and not only on the tile size.

    Args:
        tile: The tile to build a mask for.
        plan: The plan the tile belongs to, used for image bounds and overlap.
        mode: Ramp shape, see :func:`_ramp`.

    Returns:
        Float32 array of shape ``(tile.height, tile.width)`` with values in
        ``(0, 1]``, maximal in the tile interior.
    """
    height, width = tile.height, tile.width
    weights = np.ones((height, width), dtype=np.float32)

    band_rows = min(plan.overlap, height // 2)
    band_cols = min(plan.overlap, width // 2)

    if band_rows > 0:
        ramp = _ramp(band_rows, mode)
        if tile.row0 > 0:
            weights[:band_rows, :] *= ramp[:, None]
        if tile.row1 < plan.image_height:
            weights[height - band_rows:, :] *= ramp[::-1][:, None]

    if band_cols > 0:
        ramp = _ramp(band_cols, mode)
        if tile.col0 > 0:
            weights[:, :band_cols] *= ramp[None, :]
        if tile.col1 < plan.image_width:
            weights[:, width - band_cols:] *= ramp[::-1][None, :]

    np.maximum(weights, _WEIGHT_FLOOR, out=weights)
    return weights


def fit_scale_shift(
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Least-squares fit of ``scale * source + shift ~= target``.

    Used to bring a freshly predicted tile into the value frame established by
    the tiles already placed. Degenerate inputs fall back gracefully: a source
    with (near) zero variance yields a shift-only fit, and too few samples
    yields the identity transform. Both fallbacks are safe — they leave the
    tile unscaled rather than applying a wild extrapolation derived from a
    handful of pixels.

    Args:
        source: Values to be transformed, any shape.
        target: Reference values, same shape as ``source``.
        weights: Optional non-negative per-sample weights, same shape. Samples
            in the middle of the overlap should count more than samples at its
            feathered extremes, which is what the caller passes here.

    Returns:
        ``(scale, shift)`` as Python floats.

    Raises:
        ValueError: If ``source`` and ``target`` shapes differ.
    """
    if source.shape != target.shape:
        raise ValueError(
            f"source and target must have the same shape, got {source.shape} "
            f"and {target.shape}."
        )

    src = source.reshape(-1).astype(np.float64)
    tgt = target.reshape(-1).astype(np.float64)
    if weights is None:
        wgt = np.ones_like(src)
    else:
        wgt = np.clip(weights.reshape(-1).astype(np.float64), 0.0, None)

    finite = np.isfinite(src) & np.isfinite(tgt) & (wgt > 0.0)
    src, tgt, wgt = src[finite], tgt[finite], wgt[finite]

    if src.size < _MIN_ALIGN_PIXELS:
        return (1.0, 0.0)

    total = wgt.sum()
    if total <= 0.0:
        return (1.0, 0.0)

    mean_src = float(np.dot(wgt, src) / total)
    mean_tgt = float(np.dot(wgt, tgt) / total)
    centred_src = src - mean_src
    variance = float(np.dot(wgt, centred_src * centred_src) / total)

    if variance <= 1e-12:
        # Flat overlap (e.g. open water, or a uniform synthetic test patch):
        # scale is unidentifiable, so correct the offset only.
        return (1.0, mean_tgt - mean_src)

    covariance = float(np.dot(wgt, centred_src * (tgt - mean_tgt)) / total)
    scale = covariance / variance
    shift = mean_tgt - scale * mean_src
    return (scale, shift)


@dataclass(frozen=True)
class OverlapOffset:
    """One measured value-frame offset between two overlapping tiles.

    Attributes:
        lower: Index of the lower-numbered tile of the pair.
        upper: Index of the higher-numbered tile of the pair.
        offset: Weighted mean of ``upper_values - lower_values`` over the
            shared pixels. The solve looks for offsets satisfying
            ``b_lower - b_upper = offset``, which is what makes the two tiles
            agree on the pixels they share.
        weight: Confidence in ``offset``; see :func:`overlap_offset`.
        pixels: Number of usable shared pixels the pair contributed.
    """

    lower: int
    upper: int
    offset: float
    weight: float
    pixels: int


def overlap_offset(
    lower_index: int,
    upper_index: int,
    lower_values: np.ndarray,
    upper_values: np.ndarray,
    weights: np.ndarray,
) -> OverlapOffset | None:
    """Measure the offset between two predictions of the same pixels.

    Only an additive offset is estimated. A *scale* is not identifiable from
    real overlaps: ordinary least squares returns ``r * sd_ref / sd_src``, and
    measured agreement between two neighbouring Depth Anything passes averages
    ``|r|`` around 0.6-0.7 and goes outright negative on a substantial minority
    of pairs, so the fitted scale is attenuated toward zero and arbitrarily
    signed. An offset has no such failure mode. See ``docs/PROJECT_CONTEXT.md``
    section 4.7 for the measurements.

    The returned ``weight`` is the inverse variance of the offset estimate:
    ``n_eff / var(upper - lower)``, where ``n_eff`` is Kish's effective sample
    size for the supplied per-pixel weights. That is the best linear unbiased
    weighting for a set of mean-difference observations, and it is not a tuned
    constant: it falls out of what the estimate actually is. It also does the
    right thing on bad pairs for free, because
    ``var(upper - lower) = var_u + var_l - 2 r sd_u sd_l`` is largest exactly
    when the two predictions disagree or anti-correlate.

    Args:
        lower_index: Index of the lower-numbered tile.
        upper_index: Index of the higher-numbered tile.
        lower_values: The lower tile's values on the shared region.
        upper_values: The upper tile's values on the same region, same shape.
        weights: Non-negative per-pixel weights on that region, same shape.
            The caller passes the product of the two tiles' blend weights, so
            pixels that both tiles are confident about count for most.

    Returns:
        The measurement, or ``None`` if the pair has too few usable pixels to
        say anything, in which case it simply does not constrain the solve.

    Raises:
        ValueError: If the three arrays do not all have the same shape.
    """
    if not (lower_values.shape == upper_values.shape == weights.shape):
        raise ValueError(
            "lower_values, upper_values and weights must have the same shape, "
            f"got {lower_values.shape}, {upper_values.shape}, {weights.shape}."
        )

    difference = upper_values.reshape(-1).astype(np.float64) - lower_values.reshape(
        -1
    ).astype(np.float64)
    wgt = np.clip(weights.reshape(-1).astype(np.float64), 0.0, None)
    usable = np.isfinite(difference) & (wgt > 0.0)
    difference, wgt = difference[usable], wgt[usable]

    if difference.size < _MIN_ALIGN_PIXELS:
        return None
    total = float(wgt.sum())
    square_total = float(np.dot(wgt, wgt))
    if total <= 0.0 or square_total <= 0.0:
        return None

    offset = float(np.dot(wgt, difference) / total)
    residual = difference - offset
    variance = float(np.dot(wgt, residual * residual) / total)
    effective_samples = total * total / square_total
    weight = effective_samples / max(variance, _MIN_OFFSET_VARIANCE)
    return OverlapOffset(
        lower=lower_index,
        upper=upper_index,
        offset=offset,
        weight=float(weight),
        pixels=int(difference.size),
    )


def solve_tile_offsets(
    observations: Sequence[OverlapOffset],
    tile_count: int,
) -> np.ndarray:
    """Solve for one additive offset per tile, globally and all at once.

    Minimises ``sum_ij w_ij (b_i - b_j - d_ij)^2`` over every overlapping pair
    simultaneously. This is deliberately *not* a sequential pass in which each
    tile is fitted onto whatever has already been placed: a sequential chain
    accumulates its own errors with hop count, and its answer depends on the
    order tiles happen to arrive in. Here every pair is one equation in one
    linear system, so there is no chain and no drift, and permuting the tiles
    cannot change the answer.

    The normal equations are a weighted graph Laplacian, which is singular
    because adding a constant to every offset leaves the objective unchanged.
    The gauge is fixed by requiring the offsets to sum to zero, which keeps
    alignment from silently shifting the whole scene's value frame.

    Args:
        observations: Measured pairwise offsets. Pairs with a non-positive or
            non-finite weight are ignored.
        tile_count: Number of tiles in the plan.

    Returns:
        Float64 array of ``tile_count`` offsets summing to zero. All zeros if
        there is nothing to solve.

    Raises:
        ValueError: If any observation refers to a tile outside the plan.
    """
    if tile_count <= 1:
        return np.zeros(max(tile_count, 0), dtype=np.float64)

    usable = [
        o for o in observations
        if np.isfinite(o.weight) and o.weight > 0.0 and np.isfinite(o.offset)
    ]
    for o in usable:
        if not (0 <= o.lower < tile_count and 0 <= o.upper < tile_count):
            raise ValueError(
                f"Observation refers to tiles {o.lower}/{o.upper}, outside a "
                f"plan of {tile_count} tiles."
            )
    if not usable:
        return np.zeros(tile_count, dtype=np.float64)

    # Cap the spread of weights before assembling, so one near-perfect overlap
    # cannot turn into a hard constraint that swamps the rest.
    raw = np.array([o.weight for o in usable], dtype=np.float64)
    ceiling = float(raw.min()) * _MAX_WEIGHT_RATIO
    capped = np.minimum(raw, ceiling)

    laplacian = np.zeros((tile_count, tile_count), dtype=np.float64)
    rhs = np.zeros(tile_count, dtype=np.float64)
    for o, w in zip(usable, capped, strict=True):
        laplacian[o.lower, o.lower] += w
        laplacian[o.upper, o.upper] += w
        laplacian[o.lower, o.upper] -= w
        laplacian[o.upper, o.lower] -= w
        rhs[o.lower] += w * o.offset
        rhs[o.upper] -= w * o.offset

    # Gauge: sum(offsets) = 0, added as a rank-one term that removes the
    # constant null space without changing the solution on its complement.
    gauged = laplacian + float(capped.mean()) / tile_count
    try:
        offsets = np.linalg.solve(gauged, rhs)
    except np.linalg.LinAlgError:
        # Only reachable if the overlap graph is disconnected, which a plan
        # from plan_tiles never is. Least squares picks the minimum-norm
        # solution, which is the sensible reading of an underdetermined gauge.
        offsets = np.linalg.lstsq(gauged, rhs, rcond=None)[0]
    if not np.all(np.isfinite(offsets)):
        logger.warning(
            "Tile offset solve produced non-finite values; leaving tiles "
            "unaligned rather than corrupting the scene."
        )
        return np.zeros(tile_count, dtype=np.float64)
    return offsets - float(offsets.mean())


def _overlap_regions(plan: TilePlan) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Every ``(lower, upper, region)`` pair of tiles that share pixels.

    Args:
        plan: The tile plan.

    Returns:
        List of ``(lower_index, upper_index, (row0, row1, col0, col1))`` in
        image coordinates, for lower < upper.
    """
    pairs: list[tuple[int, int, tuple[int, int, int, int]]] = []
    tiles = list(plan)
    for a in tiles:
        for b in tiles:
            if b.index <= a.index:
                continue
            row0, row1 = max(a.row0, b.row0), min(a.row1, b.row1)
            col0, col1 = max(a.col0, b.col0), min(a.col1, b.col1)
            if row1 > row0 and col1 > col0:
                pairs.append((a.index, b.index, (row0, row1, col0, col1)))
    return pairs


class FeatheredStitcher:
    """Accumulate per-tile depth predictions into one seamless full-size map.

    Tiles are consumed one at a time via :meth:`add`, so a caller running
    inference tile-by-tile never holds more than one tile's prediction plus the
    two full-size accumulators in memory. Call :meth:`result` once every tile
    in the plan has been added.

    With ``align=True`` the tiles are additionally brought into a common value
    frame by :func:`solve_tile_offsets`. That solve needs every overlap at
    once, so it runs in :meth:`result`; :meth:`add` only measures each pair as
    the second of its two tiles arrives. Memory stays bounded because only the
    overlap strips shared with not-yet-added tiles are retained, never whole
    tiles.

    Example:
        >>> plan = plan_tiles(8, 8, 4, 2)
        >>> stitcher = FeatheredStitcher(plan, align=False)
        >>> for tile in plan:
        ...     stitcher.add(tile, np.ones((tile.height, tile.width), np.float32))
        >>> float(stitcher.result().min())
        1.0
    """

    def __init__(
        self,
        plan: TilePlan,
        feather: FeatherMode = "cosine",
        align: bool = True,
    ) -> None:
        """Initialise the accumulators.

        Args:
            plan: The tile plan whose tiles will be added.
            feather: Ramp shape passed to :func:`feather_weights`.
            align: Whether to solve for one value-frame offset per tile across
                all overlaps before blending. Off leaves each tile exactly as
                predicted.
        """
        self.plan = plan
        self.feather = feather
        self.align = align
        self._values = np.zeros(
            (plan.image_height, plan.image_width), dtype=np.float64
        )
        self._weights = np.zeros(
            (plan.image_height, plan.image_width), dtype=np.float64
        )
        self._added: set[int] = set()
        self._tiles = {tile.index: tile for tile in plan}
        self._regions = _overlap_regions(plan) if align else []
        self._pending: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._observations: list[OverlapOffset] = []
        self._offsets: np.ndarray | None = None
        self._overlap_pixels: dict[int, int] = {}

    @property
    def adjustments(self) -> list[dict[str, float]]:
        """Per-tile ``scale``/``shift``/``overlap_pixels`` records.

        Recorded for the metadata sidecar: a run where some tile needed a large
        shift is a run whose seams are worth eyeballing, and that is exactly the
        kind of thing that is impossible to reconstruct after the fact.
        ``scale`` is always 1.0 and is kept so the sidecar schema does not
        change; this stitcher no longer fits a scale, because a scale is not
        identifiable from real overlaps.

        Available once :meth:`result` has run, since the offsets are solved
        globally rather than tile by tile.
        """
        offsets = self._offsets
        records = []
        for index in sorted(self._tiles):
            shared = sum(
                1 for low, up, _ in self._regions if index in (low, up)
            )
            records.append({
                "tile_index": float(index),
                "scale": 1.0,
                "shift": float(offsets[index]) if offsets is not None else 0.0,
                "overlap_pixels": float(self._overlap_pixels.get(index, 0)),
                "overlap_pairs": float(shared),
            })
        return records

    def add(self, tile: Tile, depth: np.ndarray) -> None:
        """Blend one tile's prediction into the canvas.

        Args:
            tile: The tile whose region ``depth`` covers. Must belong to the
                plan this stitcher was constructed with.
            depth: Float array of shape ``(tile.height, tile.width)``.

        Raises:
            ValueError: If the shape does not match the tile, or if the tile
                was already added.
        """
        if depth.shape != (tile.height, tile.width):
            raise ValueError(
                f"Tile {tile.index} expects depth of shape "
                f"{(tile.height, tile.width)}, got {depth.shape}."
            )
        if tile.index in self._added:
            raise ValueError(f"Tile {tile.index} has already been added.")

        rows, cols = tile.slices
        values = depth.astype(np.float64, copy=True)
        weights = feather_weights(tile, self.plan, self.feather).astype(np.float64)

        if self._added:
            existing = self._weights[rows, cols] > 0.0
            # Recorded whether or not alignment runs: how much overlap a tile
            # actually had is the first thing to look at when a seam is odd,
            # and it is what tells you whether a solve had anything to go on.
            self._overlap_pixels[tile.index] = int(existing.sum())
        else:
            self._overlap_pixels[tile.index] = 0

        if self.align:
            self._measure_overlaps(tile, values, weights)

        self._values[rows, cols] += values * weights
        self._weights[rows, cols] += weights
        self._added.add(tile.index)

    def _measure_overlaps(
        self, tile: Tile, values: np.ndarray, weights: np.ndarray
    ) -> None:
        """Record this tile's overlaps, or close out ones already half-seen.

        Each pair needs both tiles' values on the shared pixels, and the two
        arrive at different times. Whichever arrives *first* parks its strip;
        the second measures the pair and frees it. Which of the two that is
        must not matter: callers are free to add tiles in any order, and the
        measured offset is defined by tile index, not by arrival. Only strips
        bridging added and not-yet-added tiles are ever held, so the peak is a
        band of overlaps rather than a grid of tiles.

        Args:
            tile: The tile being added.
            values: Its prediction.
            weights: Its blend weights.

        Returns:
            None.
        """
        def crop(region: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
            row0, row1, col0, col1 = region
            rows = slice(row0 - tile.row0, row1 - tile.row0)
            cols = slice(col0 - tile.col0, col1 - tile.col0)
            return values[rows, cols], weights[rows, cols]

        for lower, upper, region in self._regions:
            if tile.index not in (lower, upper):
                continue
            parked = self._pending.pop((lower, upper), None)
            own, own_weight = crop(region)
            if parked is None:
                self._pending[(lower, upper)] = (own.copy(), own_weight.copy())
                continue
            other_values, other_weight = parked
            if tile.index == upper:
                lower_values, upper_values = other_values, own
            else:
                lower_values, upper_values = own, other_values
            measured = overlap_offset(
                lower, upper, lower_values, upper_values,
                # Both tiles must be confident about a pixel for it to carry
                # much say in where their value frames sit.
                weights=other_weight * own_weight,
            )
            if measured is not None:
                self._observations.append(measured)

    def result(self) -> np.ndarray:
        """Normalise the accumulators and return the stitched depth map.

        Returns:
            Float32 array of shape ``(image_height, image_width)``.

        Raises:
            ValueError: If any tile in the plan was never added, which would
                leave uncovered pixels rather than merely imprecise ones.
        """
        missing = {tile.index for tile in self.plan} - self._added
        if missing:
            raise ValueError(
                f"Cannot stitch: {len(missing)} tile(s) were never added "
                f"(indices {sorted(missing)[:8]}...)."
            )
        uncovered = int((self._weights <= 0.0).sum())
        if uncovered:
            # plan_tiles guarantees full coverage, so this indicates a plan that
            # was constructed by hand or mutated.
            raise ValueError(
                f"Cannot stitch: {uncovered} pixel(s) received no tile coverage."
            )

        values = self._values
        if self.align:
            self._offsets = solve_tile_offsets(self._observations, len(self.plan))
            # An offset is additive and blending is a weighted mean, so the
            # offsets can be folded into the finished canvas rather than
            # re-blending: each pixel moves by the blend-weighted mean of the
            # offsets of the tiles covering it. Accumulated into a copy so that
            # calling result() twice does not apply them twice.
            values = self._values.copy()
            for tile in self.plan:
                offset = float(self._offsets[tile.index])
                if offset == 0.0:
                    continue
                rows, cols = tile.slices
                values[rows, cols] += (
                    feather_weights(tile, self.plan, self.feather).astype(np.float64)
                    * offset
                )
            largest = float(np.abs(self._offsets).max()) if len(self._offsets) else 0.0
            logger.debug(
                "Aligned %d tiles from %d overlapping pairs; largest offset %.4g",
                len(self.plan), len(self._observations), largest,
            )
        return (values / self._weights).astype(np.float32)


def stitch_tiles(
    plan: TilePlan,
    depths: Sequence[np.ndarray],
    feather: FeatherMode = "cosine",
    align: bool = True,
) -> np.ndarray:
    """Stitch a full sequence of tile predictions at once (convenience wrapper).

    Prefer :class:`FeatheredStitcher` in the inference path, where tiles are
    produced one at a time and holding them all is wasteful. This helper exists
    for tests and for callers that already have every tile in hand.

    Args:
        plan: The plan the depths correspond to.
        depths: One array per tile, in the plan's raster order.
        feather: Ramp shape.
        align: Whether to solve per-tile value-frame offsets before blending,
            see :class:`FeatheredStitcher`.

    Returns:
        The stitched float32 depth map.

    Raises:
        ValueError: If the number of depths does not match the plan.
    """
    if len(depths) != len(plan):
        raise ValueError(
            f"Expected {len(plan)} tile arrays for this plan, got {len(depths)}."
        )
    stitcher = FeatheredStitcher(plan, feather=feather, align=align)
    for tile, depth in zip(plan, depths, strict=True):
        stitcher.add(tile, depth)
    return stitcher.result()
