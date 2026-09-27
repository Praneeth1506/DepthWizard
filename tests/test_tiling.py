"""Unit tests for tile planning and feathered stitching.

These are the tests that must always run: they exercise the geometry that
silently corrupts an entire elevation map when it is wrong, and they do it with
dummy NumPy arrays only — no checkpoint, no network, no GPU. The whole file
runs in well under a second.
"""

from __future__ import annotations

import numpy as np
import pytest

from stage1_depth.tiling import (
    FeatheredStitcher,
    OverlapOffset,
    TilePlan,
    feather_weights,
    fit_scale_shift,
    overlap_offset,
    plan_tiles,
    solve_tile_offsets,
    stitch_tiles,
)


def _ramp_image(height: int, width: int) -> np.ndarray:
    """Build a smooth, strictly non-constant test surface.

    A diagonal ramp plus a sinusoid gives every tile real structure and a
    non-degenerate variance, which is what the scale/shift fit needs.

    Args:
        height: Image height.
        width: Image width.

    Returns:
        Float32 array of shape ``(height, width)``.
    """
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    cols = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    return (rows + cols + 0.25 * np.sin(6.0 * np.pi * cols) * np.cos(4.0 * np.pi * rows)).astype(
        np.float32
    )


class TestPlanTiles:
    """Coverage and geometry of :func:`plan_tiles`."""

    def test_small_image_is_a_single_untiled_pass(self) -> None:
        """An image within the tile budget yields exactly one full-size tile."""
        plan = plan_tiles(600, 800, 1024, 128)
        assert len(plan) == 1
        assert not plan.is_tiled
        tile = plan.tiles[0]
        assert (tile.row0, tile.row1, tile.col0, tile.col1) == (0, 600, 0, 800)

    def test_exactly_max_size_is_not_tiled(self) -> None:
        """An image the size of the tile budget is a boundary, not an overflow."""
        plan = plan_tiles(1024, 1024, 1024, 128)
        assert len(plan) == 1

    @pytest.mark.parametrize(
        ("height", "width", "tile", "overlap"),
        [
            (2000, 3000, 1024, 128),
            (1025, 1025, 1024, 128),
            (5000, 700, 512, 64),
            (333, 777, 128, 32),
            (2048, 2048, 1024, 0),
        ],
    )
    def test_tiles_cover_every_pixel(
        self, height: int, width: int, tile: int, overlap: int
    ) -> None:
        """Every pixel is covered by at least one tile, with nothing out of bounds."""
        plan = plan_tiles(height, width, tile, overlap)
        coverage = np.zeros((height, width), dtype=np.int32)
        for item in plan:
            assert 0 <= item.row0 < item.row1 <= height
            assert 0 <= item.col0 < item.col1 <= width
            coverage[item.slices] += 1
        assert coverage.min() >= 1, "some pixels were never covered by a tile"

    def test_neighbouring_tiles_actually_overlap(self) -> None:
        """Interior neighbours share at least the requested overlap band."""
        plan = plan_tiles(3000, 3000, 1024, 128)
        by_grid = {(t.grid_row, t.grid_col): t for t in plan}
        left = by_grid[(0, 0)]
        right = by_grid[(0, 1)]
        assert left.col1 - right.col0 >= 128

    def test_last_tile_is_flush_with_the_image_edge(self) -> None:
        """The final tile ends exactly at the boundary, with no runt tile."""
        plan = plan_tiles(1500, 1500, 1024, 128)
        assert max(t.row1 for t in plan) == 1500
        assert max(t.col1 for t in plan) == 1500
        assert all(t.height == 1024 and t.width == 1024 for t in plan)

    def test_tiles_are_in_raster_order(self) -> None:
        """Raster order is a precondition of the stitcher's alignment step."""
        plan = plan_tiles(2500, 2500, 1024, 128)
        keys = [(t.grid_row, t.grid_col) for t in plan]
        assert keys == sorted(keys)
        assert [t.index for t in plan] == list(range(len(plan)))

    @pytest.mark.parametrize(
        ("height", "width", "tile", "overlap"),
        [(0, 100, 256, 32), (100, -1, 256, 32), (100, 100, 256, 256), (100, 100, 256, -1)],
    )
    def test_invalid_geometry_is_rejected(
        self, height: int, width: int, tile: int, overlap: int
    ) -> None:
        """Bad geometry raises rather than producing a silently broken plan."""
        with pytest.raises(ValueError):
            plan_tiles(height, width, tile, overlap)


class TestFeatherWeights:
    """Behaviour of the blend masks."""

    def test_weights_are_strictly_positive_and_bounded(self) -> None:
        """Masks stay inside (0, 1] so the normalising division is always safe."""
        plan = plan_tiles(2000, 2000, 1024, 128)
        for tile in plan:
            weights = feather_weights(tile, plan)
            assert weights.shape == (tile.height, tile.width)
            assert weights.min() > 0.0
            assert weights.max() <= 1.0

    def test_image_border_edges_are_not_ramped(self) -> None:
        """Edges with no neighbour keep full weight; interior edges taper."""
        plan = plan_tiles(2000, 2000, 1024, 128)
        top_left = plan.tiles[0]
        weights = feather_weights(top_left, plan)
        assert weights[0, 0] == pytest.approx(1.0)
        # The bottom and right edges of this tile face neighbours, so they ramp.
        assert weights[-1, 512] < 0.5
        assert weights[512, -1] < 0.5

    def test_single_tile_plan_has_uniform_weights(self) -> None:
        """With no neighbours at all, nothing is feathered."""
        plan = plan_tiles(300, 400, 1024, 128)
        weights = feather_weights(plan.tiles[0], plan)
        assert np.allclose(weights, 1.0)

    def test_ramps_form_a_partition_of_unity_at_nominal_overlap(self) -> None:
        """Where the real overlap equals the nominal one, ramps sum to exactly 1.

        Width 1920 with a 1024 tile and 896 stride places tiles at 0 and 896,
        so the two tiles overlap by exactly the requested 128 px and their
        complementary cosine ramps cancel before normalisation ever runs.
        """
        plan = plan_tiles(256, 1920, 1024, 128)
        assert len(plan) == 2
        accumulated = np.zeros((plan.image_height, plan.image_width), dtype=np.float64)
        for tile in plan:
            accumulated[tile.slices] += feather_weights(tile, plan, "cosine")
        assert np.allclose(accumulated, 1.0, atol=1e-5)

    def test_flush_snapped_edge_still_blends_without_a_step(self) -> None:
        """A wider-than-nominal overlap is handled by normalisation, not ramps.

        When the final tile is snapped flush to the image edge it can overlap
        its neighbour by far more than ``overlap`` px. In the middle of such a
        band both ramps sit at full weight, so the masks sum to 2 rather than 1
        — that is fine, because the stitcher divides by the accumulated weight.
        What must not happen is a discontinuity, so this checks the normalised
        contribution of one tile varies smoothly from 1 to 0 across the band.
        """
        plan = plan_tiles(256, 1024 + 512, 1024, 128)
        assert len(plan) == 2
        first, second = plan.tiles
        assert first.col1 - second.col0 > plan.overlap

        accumulated = np.zeros((plan.image_height, plan.image_width), dtype=np.float64)
        first_weights = np.zeros_like(accumulated)
        for tile in plan:
            weights = feather_weights(tile, plan, "cosine")
            accumulated[tile.slices] += weights
            if tile.index == 0:
                first_weights[tile.slices] += weights

        assert accumulated.min() > 0.0
        share = (first_weights / accumulated)[plan.image_height // 2]
        assert share[0] == pytest.approx(1.0)
        assert share[-1] == pytest.approx(0.0, abs=1e-6)
        assert np.all(np.diff(share) <= 1e-9), "normalised share must not increase"
        assert np.abs(np.diff(share)).max() < 0.05, "no step across the blend band"

    @pytest.mark.parametrize("mode", ["cosine", "linear"])
    def test_weights_increase_monotonically_into_the_tile(self, mode: str) -> None:
        """A ramp must be monotonic, otherwise blending oscillates at a seam."""
        plan = plan_tiles(2000, 2000, 1024, 128)
        interior = [t for t in plan if t.row0 > 0][0]
        weights = feather_weights(interior, plan, mode)  # type: ignore[arg-type]
        column = weights[:128, interior.width // 2]
        assert np.all(np.diff(column) > 0)


class TestFitScaleShift:
    """The least-squares alignment used to reconcile per-tile depth scales."""

    def test_recovers_a_known_affine_transform(self) -> None:
        """A clean affine relationship is recovered to numerical precision."""
        rng = np.random.default_rng(0)
        source = rng.normal(size=(64, 64)).astype(np.float32)
        target = 2.5 * source + 7.0
        scale, shift = fit_scale_shift(source, target)
        assert scale == pytest.approx(2.5, rel=1e-6)
        assert shift == pytest.approx(7.0, abs=1e-5)

    def test_constant_source_falls_back_to_shift_only(self) -> None:
        """Scale is unidentifiable on a flat patch, so only the offset moves."""
        source = np.full((32, 32), 3.0)
        target = np.full((32, 32), 9.0)
        scale, shift = fit_scale_shift(source, target)
        assert scale == pytest.approx(1.0)
        assert shift == pytest.approx(6.0)

    def test_too_few_samples_falls_back_to_identity(self) -> None:
        """A handful of pixels cannot justify rescaling a whole tile."""
        source = np.arange(9, dtype=np.float64).reshape(3, 3)
        scale, shift = fit_scale_shift(source, source * 5.0 + 1.0)
        assert (scale, shift) == (1.0, 0.0)

    def test_non_finite_samples_are_ignored(self) -> None:
        """NaNs in an overlap must not poison the fit."""
        rng = np.random.default_rng(1)
        source = rng.normal(size=(64, 64))
        target = 3.0 * source - 2.0
        contaminated = target.copy()
        contaminated[0, :10] = np.nan
        source_with_nan = source.copy()
        source_with_nan[1, :10] = np.inf
        scale, shift = fit_scale_shift(source_with_nan, contaminated)
        assert scale == pytest.approx(3.0, rel=1e-6)
        assert shift == pytest.approx(-2.0, abs=1e-6)

    def test_mismatched_shapes_are_rejected(self) -> None:
        """Shape mismatches are a caller bug and must not be broadcast away."""
        with pytest.raises(ValueError):
            fit_scale_shift(np.zeros((4, 4)), np.zeros((5, 5)))


class TestStitching:
    """End-to-end stitching behaviour, all with dummy arrays."""

    def test_constant_tiles_reconstruct_the_constant(self) -> None:
        """Blending must be an average, not a sum: weights are divided out."""
        plan = plan_tiles(700, 900, 256, 64)
        tiles = [np.full((t.height, t.width), 4.2, dtype=np.float32) for t in plan]
        stitched = stitch_tiles(plan, tiles, align=False)
        assert stitched.shape == (700, 900)
        assert np.allclose(stitched, 4.2, atol=1e-5)

    def test_consistent_tiles_reconstruct_the_source_exactly(self) -> None:
        """Tiles cut from one surface must stitch back to that surface."""
        truth = _ramp_image(500, 900)
        plan = plan_tiles(500, 900, 256, 64)
        tiles = [tile.crop(truth).copy() for tile in plan]
        stitched = stitch_tiles(plan, tiles, align=True)
        assert np.abs(stitched - truth).max() < 1e-4

    def test_unaligned_stitching_leaves_visible_seams(self) -> None:
        """Guard the premise: without alignment, scrambled tiles do not recover.

        If this ever starts passing at the aligned tolerance, alignment has
        stopped doing anything and the test above would be vacuous.
        """
        truth = _ramp_image(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        rng = np.random.default_rng(7)
        tiles = []
        for tile in plan:
            tiles.append(tile.crop(truth) * float(rng.uniform(0.5, 2.0)))

        stitched = stitch_tiles(plan, tiles, align=False)
        recovered_scale, recovered_shift = fit_scale_shift(stitched, truth)
        residual = np.abs(stitched * recovered_scale + recovered_shift - truth).max()
        assert residual > 1e-2

    def test_feathering_is_smoother_than_hard_tile_boundaries(self) -> None:
        """Feathering must beat a hard cut where two tiles disagree.

        Two tiles with a constant offset between them produce a step at the
        seam when cut hard. Feathered blending has to spread that disagreement
        across the overlap, which shows up as a much smaller maximum gradient.
        """
        height, width, tile_size, overlap = 128, 320, 128, 64
        plan = plan_tiles(height, width, tile_size, overlap)
        assert plan.grid_cols > 1

        base = np.tile(
            np.linspace(0.0, 1.0, width, dtype=np.float32), (height, 1)
        )
        tiles = [
            tile.crop(base) + (0.0 if tile.grid_col == 0 else 1.0) for tile in plan
        ]

        feathered = stitch_tiles(plan, tiles, feather="cosine", align=False)

        hard = np.empty((height, width), dtype=np.float32)
        for tile, values in zip(plan, tiles, strict=True):
            hard[tile.slices] = values

        feathered_step = np.abs(np.diff(feathered, axis=1)).max()
        hard_step = np.abs(np.diff(hard, axis=1)).max()
        assert feathered_step < hard_step / 5.0

    def test_stitcher_rejects_a_wrong_shaped_tile(self) -> None:
        """A shape mismatch is a bug; it must not be silently cropped."""
        plan = plan_tiles(400, 400, 256, 64)
        stitcher = FeatheredStitcher(plan)
        with pytest.raises(ValueError, match="expects depth of shape"):
            stitcher.add(plan.tiles[0], np.zeros((10, 10), dtype=np.float32))

    def test_stitcher_rejects_a_duplicate_tile(self) -> None:
        """Adding a tile twice would double-weight its region."""
        plan = plan_tiles(400, 400, 256, 64)
        stitcher = FeatheredStitcher(plan)
        depth = np.zeros((plan.tiles[0].height, plan.tiles[0].width), dtype=np.float32)
        stitcher.add(plan.tiles[0], depth)
        with pytest.raises(ValueError, match="already been added"):
            stitcher.add(plan.tiles[0], depth)

    def test_result_requires_every_tile(self) -> None:
        """Stitching an incomplete plan must fail loudly, not leave holes."""
        plan = plan_tiles(400, 400, 256, 64)
        stitcher = FeatheredStitcher(plan)
        stitcher.add(plan.tiles[0], np.zeros((256, 256), dtype=np.float32))
        with pytest.raises(ValueError, match="never added"):
            stitcher.result()

    def test_wrong_number_of_tiles_is_rejected(self) -> None:
        """The convenience wrapper checks the sequence length up front."""
        plan = plan_tiles(400, 400, 256, 64)
        with pytest.raises(ValueError, match="Expected"):
            stitch_tiles(plan, [np.zeros((256, 256), dtype=np.float32)])

    def test_adjustments_are_recorded_for_metadata(self) -> None:
        """Per-tile scale/shift records reach the sidecar, one per tile."""
        truth = _ramp_image(400, 700)
        plan = plan_tiles(400, 700, 256, 64)
        stitcher = FeatheredStitcher(plan, align=True)
        for tile in plan:
            stitcher.add(tile, tile.crop(truth) * 2.0)
        stitcher.result()
        adjustments = stitcher.adjustments
        assert len(adjustments) == len(plan)
        assert adjustments[0]["scale"] == 1.0  # first tile defines the frame
        assert all("overlap_pixels" in entry for entry in adjustments)

    def test_output_dtype_is_float32(self) -> None:
        """Accumulation happens in float64; the deliverable is float32."""
        plan = plan_tiles(300, 300, 128, 32)
        tiles = [np.ones((t.height, t.width), dtype=np.float32) for t in plan]
        assert stitch_tiles(plan, tiles, align=False).dtype == np.float32


def _scaled_truth(height: int, width: int, sigma: float = 10.0) -> np.ndarray:
    """A ramp rescaled to a chosen standard deviation.

    The alignment tests compare offsets against terrain variation, so the two
    have to be on comparable scales or the test measures nothing.

    Args:
        height: Image height.
        width: Image width.
        sigma: Target standard deviation.

    Returns:
        Float array of shape ``(height, width)``.
    """
    base = _ramp_image(height, width)
    return (base - base.mean()) / base.std() * sigma


def _overlap_correlations(plan: TilePlan, tiles: list[np.ndarray]) -> np.ndarray:
    """Absolute correlation between the two predictions on each shared region.

    This is the number that makes an alignment test meaningful or vacuous. The
    previous suite built every tile as an exact affine function of one truth
    image, which put this at 1.000000 on all 38 pairs and made the fit exact by
    construction. Every test below asserts on this directly.

    Args:
        plan: The tile plan.
        tiles: Per-tile arrays, indexed by tile index.

    Returns:
        Array of ``|r|``, one per overlapping pair.
    """
    values = []
    listed = list(plan)
    for first in listed:
        for second in listed:
            if second.index <= first.index:
                continue
            row0, row1 = max(first.row0, second.row0), min(first.row1, second.row1)
            col0, col1 = max(first.col0, second.col0), min(first.col1, second.col1)
            if row1 <= row0 or col1 <= col0:
                continue
            left = tiles[first.index][
                row0 - first.row0:row1 - first.row0,
                col0 - first.col0:col1 - first.col0,
            ].ravel()
            right = tiles[second.index][
                row0 - second.row0:row1 - second.row0,
                col0 - second.col0:col1 - second.col0,
            ].ravel()
            if left.std() < 1e-9 or right.std() < 1e-9:
                continue
            values.append(abs(float(np.corrcoef(left, right)[0, 1])))
    return np.array(values)


def _coverage_count(plan: TilePlan) -> np.ndarray:
    """How many tiles cover each pixel. @returns {np.ndarray} Integer counts."""
    counts = np.zeros((plan.image_height, plan.image_width), dtype=np.int32)
    for tile in plan:
        rows, cols = tile.slices
        counts[rows, cols] += 1
    return counts


def _offsets_of(stitcher: FeatheredStitcher) -> np.ndarray:
    """The solved per-tile offsets. @returns {np.ndarray} One per tile."""
    return np.array([entry["shift"] for entry in stitcher.adjustments])


def _stitch_with(
    plan: TilePlan, tiles: list[np.ndarray], align: bool
) -> np.ndarray:
    """Stitch and also hand back the stitcher. @returns {np.ndarray} The map."""
    stitcher = FeatheredStitcher(plan, align=align)
    for tile in plan:
        stitcher.add(tile, tiles[tile.index])
    return stitcher.result()


class TestOffsetSolver:
    """The global least-squares solve, as pure algebra on measurements."""

    def test_recovers_consistent_offsets_and_fixes_the_gauge(self) -> None:
        """Two chained observations have one answer, up to the gauge.

        If wrong: a sign-convention error in either the residual vector or the
        Laplacian gives differences of the wrong sign, and a missing gauge
        leaves the system singular.
        """
        observations = [
            OverlapOffset(0, 1, 5.0, 1.0, 1000),
            OverlapOffset(1, 2, 3.0, 1.0, 1000),
        ]
        offsets = solve_tile_offsets(observations, 3)
        assert offsets[0] - offsets[1] == pytest.approx(5.0)
        assert offsets[1] - offsets[2] == pytest.approx(3.0)
        assert offsets.sum() == pytest.approx(0.0, abs=1e-9)

    def test_a_low_confidence_pair_cannot_overrule_confident_ones(self) -> None:
        """Weighting has to actually reach the normal equations.

        If wrong: weights ignored (or applied uniformly) lets one bad overlap
        drag the whole solve. With equal weights the same inputs move tile 2
        by a very different amount, which is what the second half asserts, so
        this test cannot pass in a build that silently drops the weights.
        """
        trusted = [
            OverlapOffset(0, 1, 4.0, 100.0, 5000),
            OverlapOffset(1, 2, 4.0, 100.0, 5000),
        ]
        rogue = OverlapOffset(0, 2, 40.0, 0.01, 5000)

        weighted = solve_tile_offsets([*trusted, rogue], 3)
        uniform = solve_tile_offsets(
            [OverlapOffset(o.lower, o.upper, o.offset, 1.0, o.pixels)
             for o in [*trusted, rogue]],
            3,
        )
        clean = solve_tile_offsets(trusted, 3)

        assert np.abs(weighted - clean).max() < 0.1
        assert np.abs(uniform - clean).max() > 5.0

    def test_zero_and_non_finite_weights_are_dropped(self) -> None:
        """A pair that measured nothing must not enter the system.

        If wrong: a NaN weight or offset propagates into the solve and every
        tile comes back NaN, which would blank the whole scene.
        """
        observations = [
            OverlapOffset(0, 1, 5.0, 1.0, 1000),
            OverlapOffset(1, 2, 3.0, 1.0, 1000),
            OverlapOffset(0, 2, 99.0, 0.0, 1000),
            OverlapOffset(0, 2, np.nan, 1.0, 1000),
        ]
        offsets = solve_tile_offsets(observations, 3)
        assert np.all(np.isfinite(offsets))
        assert offsets[0] - offsets[1] == pytest.approx(5.0)

    def test_nothing_to_solve_returns_zeros(self) -> None:
        """No observations means no alignment, not an exception."""
        assert solve_tile_offsets([], 4).tolist() == [0.0, 0.0, 0.0, 0.0]
        assert solve_tile_offsets([], 1).tolist() == [0.0]

    def test_an_out_of_range_tile_is_rejected(self) -> None:
        """A mismatched plan is a caller bug, not something to index past."""
        with pytest.raises(ValueError, match="outside a plan"):
            solve_tile_offsets([OverlapOffset(0, 7, 1.0, 1.0, 100)], 3)


class TestOverlapOffset:
    """Measuring one pair, including how much to believe it."""

    def test_measures_the_offset_between_two_views(self) -> None:
        """The plain case, with the answer known independently."""
        rng = np.random.default_rng(0)
        lower = rng.normal(size=(64, 64))
        measured = overlap_offset(0, 1, lower, lower + 7.5, np.ones((64, 64)))
        assert measured is not None
        assert measured.offset == pytest.approx(7.5)

    def test_a_disagreeing_pair_is_trusted_far_less(self) -> None:
        """Confidence must fall when the two predictions disagree.

        If wrong: uniform confidence would make the solve treat an overlap of
        two unrelated predictions exactly like one where the two agree, which
        is the whole reason the previous scale fit failed.
        """
        rng = np.random.default_rng(1)
        shared = rng.normal(size=(128, 128))
        ones = np.ones((128, 128))
        agreeing = overlap_offset(0, 1, shared, shared + 2.0, ones)
        disagreeing = overlap_offset(
            0, 1, shared, rng.normal(size=(128, 128)) + 2.0, ones
        )
        assert agreeing is not None and disagreeing is not None
        assert agreeing.weight > 10.0 * disagreeing.weight

    def test_too_few_usable_pixels_measures_nothing(self) -> None:
        """A sliver of overlap should not constrain anything.

        If wrong: a handful of pixels produces a confident-looking offset and
        the tile is moved on essentially no evidence.
        """
        small = np.ones((4, 4))
        assert overlap_offset(0, 1, small, small + 1.0, small) is None

    def test_non_finite_pixels_are_ignored(self) -> None:
        """NaNs in one view must not poison the pair."""
        rng = np.random.default_rng(2)
        lower = rng.normal(size=(64, 64))
        upper = lower + 3.0
        upper[0, :8] = np.nan
        measured = overlap_offset(0, 1, lower, upper, np.ones((64, 64)))
        assert measured is not None
        assert measured.offset == pytest.approx(3.0)

    def test_mismatched_shapes_are_rejected(self) -> None:
        """Shape mismatches are a caller bug and must not be broadcast away."""
        with pytest.raises(ValueError, match="same shape"):
            overlap_offset(0, 1, np.zeros((4, 4)), np.zeros((5, 5)), np.ones((4, 4)))


class TestGlobalShiftAlignment:
    """End-to-end alignment on tiles that disagree the way real ones do."""

    def test_recovers_known_offsets_when_overlaps_carry_no_correlation(self) -> None:
        """The known-answer case, in the regime that destroyed the scale fit.

        Each tile is the same terrain plus a *known* offset plus its own
        independent noise, so the two predictions of any shared pixel disagree
        completely — the test asserts that directly, so it cannot quietly
        become the old vacuous test where every overlap had |r| = 1.

        If wrong: a flipped sign gives offsets roughly twice the applied
        magnitude in the wrong direction; a broken Laplacian or a dropped
        gauge gives something unrelated to the applied values entirely.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        applied = np.random.default_rng(11).normal(0.0, 5.0, len(plan))
        rng = np.random.default_rng(5)
        tiles = []
        for tile in plan:
            noise = rng.normal(0.0, 5.0, (tile.height, tile.width))
            tiles.append(tile.crop(truth) + (noise - noise.mean()) + applied[tile.index])

        correlations = _overlap_correlations(plan, tiles)
        # Harsher than either real scene measured (Zermatt 0.57, Pune 0.74),
        # and nowhere near the 1.000000 the previous suite had on all 38 pairs.
        assert correlations.mean() < 0.45, (
            "the tiles agree too well for this to be testing alignment: "
            f"mean |r| = {correlations.mean():.3f}"
        )
        assert correlations.min() < 0.15, (
            "no pair is anywhere near uncorrelated, so the hardest case is "
            "not covered"
        )

        stitcher = FeatheredStitcher(plan, align=True)
        for tile in plan:
            stitcher.add(tile, tiles[tile.index])
        stitcher.result()

        expected = -(applied - applied.mean())
        recovered = _offsets_of(stitcher)
        assert np.abs(recovered - expected).max() < 0.2, (
            f"recovered {np.round(recovered, 3)} against {np.round(expected, 3)}"
        )

    def test_offsets_sum_to_zero(self) -> None:
        """The gauge keeps alignment from moving the whole scene's level.

        If wrong: pinning tile 0 instead would let every other tile drag the
        scene's value frame, which matters because Stage 2 fits against these
        numbers.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        applied = np.random.default_rng(3).normal(0.0, 8.0, len(plan))
        tiles = [tile.crop(truth) + applied[tile.index] for tile in plan]

        stitcher = FeatheredStitcher(plan, align=True)
        for tile in plan:
            stitcher.add(tile, tiles[tile.index])
        stitcher.result()
        assert _offsets_of(stitcher).sum() == pytest.approx(0.0, abs=1e-9)

    def test_tile_interiors_are_translated_and_never_rescaled(self) -> None:
        """The structural guarantee that replaces the old scale fit.

        Where exactly one tile covers a pixel, the stitched value must be that
        tile's prediction plus a single constant for the whole tile.

        If wrong: any reintroduction of a per-tile scale — the failure that
        inverted six of nine tiles on real imagery — shows up here immediately,
        because a scale makes the difference vary across the tile instead of
        staying constant.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        rng = np.random.default_rng(4)
        tiles = []
        for tile in plan:
            noise = rng.normal(0.0, 4.0, (tile.height, tile.width))
            tiles.append(tile.crop(truth) + noise + rng.normal(0.0, 6.0))

        stitched = _stitch_with(plan, tiles, align=True)
        alone = _coverage_count(plan) == 1
        for tile in plan:
            rows, cols = tile.slices
            interior = alone[rows, cols]
            if interior.sum() < 100:
                continue
            difference = stitched[rows, cols][interior] - tiles[tile.index][interior]
            assert np.ptp(difference) < 1e-4, (
                f"tile {tile.index} was not a pure translation: "
                f"spread {np.ptp(difference)}"
            )

    def test_result_does_not_depend_on_the_order_tiles_arrive_in(self) -> None:
        """No chain means no order dependence.

        If wrong: a sequential fit against the accumulated canvas — the design
        being replaced — gives a different answer for every arrival order, and
        accumulates error with hop count. This test fails outright for any
        such implementation.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        rng = np.random.default_rng(6)
        tiles = []
        for tile in plan:
            noise = rng.normal(0.0, 4.0, (tile.height, tile.width))
            tiles.append(tile.crop(truth) + noise + rng.normal(0.0, 5.0))

        forward = FeatheredStitcher(plan, align=True)
        for tile in plan:
            forward.add(tile, tiles[tile.index])
        forward.result()

        backward = FeatheredStitcher(plan, align=True)
        for tile in reversed(list(plan)):
            backward.add(tile, tiles[tile.index])
        backward.result()

        assert np.allclose(_offsets_of(forward), _offsets_of(backward), atol=1e-9)

    def test_an_anticorrelated_overlap_does_not_invert_a_tile(self) -> None:
        """The exact failure that took alignment out of the default path.

        One tile is given an overlap that anti-correlates with its neighbour.
        Ordinary least squares answers that with a negative scale, which turns
        the tile upside down. An offset cannot.

        If wrong: the affected tile's correlation with the truth flips sign.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        tiles = [tile.crop(truth).copy() for tile in plan]
        victim = list(plan)[4]
        tiles[victim.index] = -tiles[victim.index] + 40.0

        stitched = _stitch_with(plan, tiles, align=True)
        rows, cols = victim.slices
        alone = _coverage_count(plan)[rows, cols] == 1
        assert alone.sum() > 100
        before = np.corrcoef(
            tiles[victim.index][alone], truth[rows, cols][alone]
        )[0, 1]
        after = np.corrcoef(
            stitched[rows, cols][alone], truth[rows, cols][alone]
        )[0, 1]
        assert after == pytest.approx(before, abs=1e-6)

    def test_realistic_disagreement_still_beats_no_alignment(self) -> None:
        """The regime real imagery actually sits in.

        Per-tile smooth disturbances put overlap agreement near |r| = 0.69,
        which is between the 0.57 measured on Zermatt and the 0.74 on Pune.
        Alignment cannot remove the disturbances, only the value-frame offsets,
        so the bar is improvement rather than recovery.

        If wrong: an implementation that does nothing, or that adds its own
        error, fails to beat the unaligned residual.
        """
        truth = _scaled_truth(600, 1000)
        plan = plan_tiles(600, 1000, 256, 64)
        applied = np.random.default_rng(11).normal(0.0, 5.0, len(plan))
        rng = np.random.default_rng(5)
        tiles = []
        for tile in plan:
            rows, cols = np.mgrid[0:tile.height, 0:tile.width]
            rows = rows / max(tile.height - 1, 1) - 0.5
            cols = cols / max(tile.width - 1, 1) - 0.5
            c = rng.normal(size=6)
            field = (c[0] + c[1] * cols + c[2] * rows + c[3] * cols * cols
                     + c[4] * rows * rows + c[5] * cols * rows)
            field = (field - field.mean()) / (field.std() or 1.0) * 3.0
            tiles.append(tile.crop(truth) + field + applied[tile.index])

        correlations = _overlap_correlations(plan, tiles)
        assert 0.4 < correlations.mean() < 0.9, (
            f"construction drifted out of the realistic band: {correlations.mean():.3f}"
        )

        def residual(image: np.ndarray) -> float:
            scale, shift = fit_scale_shift(image, truth)
            return float(np.abs(image * scale + shift - truth).std())

        unaligned = residual(_stitch_with(plan, tiles, align=False))
        aligned = residual(_stitch_with(plan, tiles, align=True))
        assert aligned < unaligned, f"aligned {aligned:.4f} vs unaligned {unaligned:.4f}"

    def test_calling_result_twice_gives_the_same_map(self) -> None:
        """Offsets are folded into the canvas, so they must not compound.

        If wrong: applying the correction in place makes the second call
        double every offset, which is the kind of thing that only shows up
        when some caller re-reads the result.
        """
        truth = _scaled_truth(300, 500)
        plan = plan_tiles(300, 500, 128, 32)
        rng = np.random.default_rng(8)
        tiles = [tile.crop(truth) + rng.normal(0.0, 5.0) for tile in plan]
        stitcher = FeatheredStitcher(plan, align=True)
        for tile in plan:
            stitcher.add(tile, tiles[tile.index])
        assert np.allclose(stitcher.result(), stitcher.result(), atol=1e-6)

    def test_a_single_tile_plan_needs_no_alignment(self) -> None:
        """An untiled image must pass straight through."""
        truth = _scaled_truth(64, 64)
        plan = plan_tiles(64, 64, 128, 16)
        stitched = _stitch_with(plan, [truth], align=True)
        assert np.abs(stitched - truth).max() < 1e-4
