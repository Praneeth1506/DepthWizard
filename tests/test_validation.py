"""Tests for the validation harness.

Verified against synthetic cases where the correct answer is known by hand, and
against the constant baseline. Nothing here needs GAMUS, a model, or a network.

The emphasis is on the failure modes that would produce a confident, wrong
number: scoring a relative map as metres, averaging per-tile RMSEs instead of
pooling, masking real ground away as if it were fill, and pooling three cities
into a headline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from validation import (
    ConstantPredictor,
    GamusGroundTruth,
    MaskRule,
    Prediction,
    SplitError,
    UnitsError,
    ValidationError,
    apply_mask,
    build_splits,
    compute_metrics,
    evaluate,
    load_prediction,
    load_splits,
)
from validation.harness import POOLED_CAVEAT
from validation.metrics import MetricAccumulator

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import run_validation  # noqa: E402

SIZE = 128

#: The production rule requires 10,000 valid pixels, sized for real 1024x1024
#: GAMUS tiles. The clause-level tests below use small synthetic arrays, so they
#: relax that floor to exercise the clause being tested rather than the size
#: guard, which has its own test.
TEST_RULE = MaskRule(min_valid_pixels=100)


def _write_truth(root: Path, stem: str, ndsm: np.ndarray, labels: np.ndarray) -> None:
    """Write one tile of synthetic ground truth in converter output format."""
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{stem}_ndsm.npy", ndsm.astype(np.float32))
    np.save(root / f"{stem}_labels.npy", labels.astype(np.uint8))


def _simple_tile(value: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Flat-height tile with two classes and a strip of unlabeled pixels."""
    ndsm = np.full((SIZE, SIZE), value, dtype=np.float32)
    labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)   # building
    labels[: SIZE // 4] = 1                             # ground
    labels[-2:] = 0                                     # unlabeled
    return ndsm, labels


class TestMetrics:
    """Known-answer checks and correct pooling."""

    def test_perfect_prediction_scores_zero(self) -> None:
        """Identical arrays must give RMSE 0, MAE 0, correlation 1."""
        truth = np.linspace(0, 40, 400).reshape(20, 20)
        result = compute_metrics(truth.copy(), truth)
        assert result.rmse == pytest.approx(0.0)
        assert result.mae == pytest.approx(0.0)
        assert result.correlation == pytest.approx(1.0)
        assert result.bias == pytest.approx(0.0)

    def test_constant_offset_is_recovered_exactly(self) -> None:
        """A +2 m offset gives RMSE 2, MAE 2, bias +2, correlation 1."""
        truth = np.linspace(0, 40, 400).reshape(20, 20)
        result = compute_metrics(truth + 2.0, truth)
        assert result.rmse == pytest.approx(2.0)
        assert result.mae == pytest.approx(2.0)
        assert result.bias == pytest.approx(2.0)
        assert result.correlation == pytest.approx(1.0)

    def test_rmse_penalises_outliers_more_than_mae(self) -> None:
        """The two metrics must not be interchangeable, or one is redundant."""
        truth = np.zeros(1000)
        pred = np.zeros(1000)
        pred[0] = 100.0
        result = compute_metrics(pred, truth)
        assert result.rmse > result.mae * 10

    def test_pooling_is_exact_not_an_average_of_rmses(self) -> None:
        """Pooled RMSE must match computing over all pixels at once.

        Averaging per-tile RMSEs would weight a small tile like a large one and
        give a number matching no definition of RMSE.
        """
        rng = np.random.default_rng(0)
        big_t, big_p = rng.normal(size=10_000), rng.normal(size=10_000)
        small_t, small_p = rng.normal(size=100) * 5, rng.normal(size=100) * 5

        pooled = MetricAccumulator()
        pooled.update(big_p, big_t)
        pooled.update(small_p, small_t)

        direct = compute_metrics(
            np.concatenate([big_p, small_p]), np.concatenate([big_t, small_t])
        )
        assert pooled.result().rmse == pytest.approx(direct.rmse)
        assert pooled.result().correlation == pytest.approx(direct.correlation)

        naive_average = (
            compute_metrics(big_p, big_t).rmse + compute_metrics(small_p, small_t).rmse
        ) / 2
        assert abs(naive_average - direct.rmse) > 1e-3, (
            "test is vacuous unless the naive average genuinely differs"
        )

    def test_merge_matches_sequential_update(self) -> None:
        """Merging accumulators must equal accumulating in one pass."""
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=500), rng.normal(size=500)
        one = MetricAccumulator()
        one.update(a, b)
        left = MetricAccumulator()
        left.update(a[:200], b[:200])
        right = MetricAccumulator()
        right.update(a[200:], b[200:])
        left.merge(right)
        assert left.result().rmse == pytest.approx(one.result().rmse)
        assert left.result().mae == pytest.approx(one.result().mae)

    def test_constant_predictor_has_no_correlation(self) -> None:
        """Zero variance means correlation is undefined, not 0 and not 1."""
        truth = np.linspace(0, 40, 4000)
        assert compute_metrics(np.full(4000, 7.0), truth).correlation is None

    def test_empty_accumulator_is_all_none(self) -> None:
        """No pixels must not produce a confident zero."""
        result = MetricAccumulator().result()
        assert result.n_pixels == 0 and result.rmse is None


class TestMasking:
    """The rules that decide which pixels count."""

    def test_fill_value_pixels_are_removed(self) -> None:
        """DC's -5.000 fill must not be scored as terrain."""
        truth = np.full((50, 50), 8.0, dtype=np.float32)
        truth[:5] = -5.0
        outcome = apply_mask(truth, None, TEST_RULE)
        assert outcome.removed["fill_value"] == 250
        assert not outcome.valid[:5].any()

    def test_exact_zeros_are_NOT_masked(self) -> None:
        """Ground level reads as exactly 0 and must survive.

        About 23% of a typical DC tile is exactly 0.000. Treating a repeated
        minimum as fill without checking its sign would delete real ground and
        bias every metric upward.
        """
        truth = np.full((50, 50), 5.0, dtype=np.float32)
        truth[:20] = 0.0                       # 40% of the tile at exactly 0
        outcome = apply_mask(truth, None, TEST_RULE)
        assert outcome.removed["tile_min_floor"] == 0
        assert outcome.valid[:20].all()
        assert not outcome.excluded

    def test_repeated_negative_minimum_is_treated_as_floor(self) -> None:
        """An unenumerated negative floor is still caught by the generic clause."""
        truth = np.full((50, 50), 5.0, dtype=np.float32)
        truth[:10] = -3.25                     # 20% at an unlisted negative value
        outcome = apply_mask(truth, None, TEST_RULE)
        assert outcome.removed["tile_min_floor"] == 500

    def test_unlabeled_pixels_do_not_exclude_a_tile(self) -> None:
        """Poor label coverage does not make the nDSM unusable.

        The tile should still be scored overall; only its per-class
        contribution shrinks.
        """
        truth = np.full((50, 50), 5.0, dtype=np.float32)
        labels = np.full((50, 50), 3, dtype=np.uint8)
        labels[:30] = 0                        # 60% unlabeled
        outcome = apply_mask(truth, labels, TEST_RULE)
        assert outcome.removed["unlabeled"] == 1500
        assert not outcome.excluded, "label coverage must not exclude a tile"
        assert outcome.invalid_fraction == 0.0

    def test_mostly_fill_tile_is_excluded(self) -> None:
        """A tile that is 80% fill is absent data, not a hard example."""
        truth = np.full((50, 50), -5.0, dtype=np.float32)
        truth[45:] = 6.0
        outcome = apply_mask(truth, None, TEST_RULE)
        assert outcome.excluded
        assert "invalid ground truth" in (outcome.exclusion_reason or "")

    def test_threshold_is_configurable(self) -> None:
        """The rule is a knob, and the knob must actually move."""
        truth = np.full((50, 50), 7.0, dtype=np.float32)
        truth[:15] = -5.0                      # 30% fill
        assert apply_mask(truth, None, TEST_RULE).excluded
        lenient = MaskRule(exclude_tile_if_masked_fraction_above=0.5,
                           min_valid_pixels=100)
        assert not apply_mask(truth, None, lenient).excluded

    def test_removal_counts_do_not_double_count(self) -> None:
        """Clause counts must sum to the number actually removed."""
        truth = np.full((40, 40), 5.0, dtype=np.float32)
        truth[:4] = -5.0
        labels = np.full((40, 40), 2, dtype=np.uint8)
        labels[:8] = 0                         # overlaps the fill rows
        outcome = apply_mask(truth, labels, TEST_RULE)
        assert sum(outcome.removed.values()) == outcome.n_total - outcome.n_valid

    def test_tiny_tile_is_excluded_by_the_pixel_floor(self) -> None:
        """A tile left with too few valid pixels is not worth scoring."""
        truth = np.full((20, 20), 5.0, dtype=np.float32)
        outcome = apply_mask(truth, None, MaskRule())
        assert outcome.excluded
        assert "valid pixels" in (outcome.exclusion_reason or "")

    def test_rule_is_serialisable_and_described(self) -> None:
        """A metric without its rule is not reproducible."""
        rule = MaskRule()
        assert rule.to_dict()["fill_values"] == [-5.0]
        assert "exclude tile" in rule.describe()


class TestPredictionUnits:
    """Refusing to score unitless predictions."""

    def test_relative_prediction_is_rejected(self) -> None:
        """The core guard: relative depth cannot be scored against metres."""
        pred = Prediction(np.zeros((4, 4), np.float32), "relative", "DC_01_25")
        with pytest.raises(UnitsError, match="cannot be scored"):
            pred.require_metres()

    def test_metric_prediction_is_accepted(self) -> None:
        """A declared-metres prediction passes the guard."""
        Prediction(np.zeros((4, 4), np.float32), "metres", "DC_01_25").require_metres()

    def test_stage1_sidecar_overrides_a_false_metres_claim(self, tmp_path: Path) -> None:
        """Claiming metres must not beat Stage 1's own 'NOT metric' record.

        This is the exact path by which a relative map would otherwise be
        scored and produce a meaningless RMSE.
        """
        np.save(tmp_path / "DC_01_25_depth.npy", np.zeros((4, 4), np.float32))
        (tmp_path / "DC_01_25_stage1.json").write_text(json.dumps({
            "depth_convention": "relative_inverse_depth; unitless; NOT metric",
            "config": {"max_tile_size": 1024},
        }), encoding="utf-8")
        with pytest.raises(UnitsError, match="unitless relative depth"):
            load_prediction(tmp_path / "DC_01_25_depth.npy", "metres")

    def test_stage1_config_is_captured_from_the_sidecar(self, tmp_path: Path) -> None:
        """Tile size changes Stage 1 values, so the config must travel along."""
        np.save(tmp_path / "t_depth.npy", np.zeros((4, 4), np.float32))
        (tmp_path / "t_stage1.json").write_text(
            json.dumps({"config": {"max_tile_size": 512, "overlap": 64}}),
            encoding="utf-8")
        pred = load_prediction(tmp_path / "t_depth.npy", "metres")
        assert pred.stage1_config["max_tile_size"] == 512

    def test_non_2d_prediction_is_rejected(self, tmp_path: Path) -> None:
        """A stack of maps is not a height map."""
        np.save(tmp_path / "x.npy", np.zeros((2, 4, 4), np.float32))
        with pytest.raises(ValidationError, match="2-D"):
            load_prediction(tmp_path / "x.npy", "metres")


class TestSplits:
    """Frozen splits, and the invariants that keep numbers comparable."""

    def test_overlapping_splits_are_rejected(self) -> None:
        """A tile in both train and val invalidates every number silently."""
        from validation.splits import EvalSplits

        with pytest.raises(SplitError, match="appears in both"):
            EvalSplits({"train": ["A_1"], "val": ["A_1"]}, "", "", "", 0, "")

    def test_duplicate_within_a_split_is_rejected(self) -> None:
        """Double-counting a tile would quietly reweight the metric."""
        from validation.splits import EvalSplits

        with pytest.raises(SplitError, match="more than"):
            EvalSplits({"train": ["A_1", "A_1"]}, "", "", "", 0, "")

    def test_build_gives_absent_city_a_validation_share(self) -> None:
        """NYC is absent from GAMUS val; the rule must repair that."""
        listing = (
            [("train", f"DC_{i}") for i in range(100)]
            + [("val", f"DC_v{i}") for i in range(25)]
            + [("train", f"NYC_{i}") for i in range(100)]
            + [("test", f"NYC_t{i}") for i in range(50)]
        )
        splits = build_splits(listing)
        val_cities = splits.city_counts("val")
        assert val_cities.get("NYC", 0) > 0, "NYC must reach validation"
        assert val_cities["DC"] == 25, "existing assignments must be untouched"
        assert len(splits.stems("train")) == 200 - val_cities["NYC"]

    def test_round_trip_preserves_membership(self, tmp_path: Path) -> None:
        """Splits must survive a save/load cycle exactly."""
        listing = [("train", f"DC_{i}") for i in range(20)] + \
                  [("val", f"DC_v{i}") for i in range(5)] + \
                  [("test", f"DC_t{i}") for i in range(5)]
        original = build_splits(listing)
        path = original.save(tmp_path / "splits.json")
        reloaded = load_splits(path)
        assert reloaded.splits == original.splits
        assert reloaded.seed == original.seed

    def test_missing_split_file_is_reported(self, tmp_path: Path) -> None:
        """A wrong --splits path fails clearly."""
        with pytest.raises(SplitError, match="not found"):
            load_splits(tmp_path / "nope.json")

    def test_frozen_project_splits_are_valid(self) -> None:
        """The committed split file must load and stay disjoint."""
        splits = load_splits(REPO / "configs" / "eval_splits.json")
        assert set(splits.splits) == {"train", "val", "test"}
        assert splits.city_counts("val").get("NYC", 0) > 0
        assert splits.rationale and splits.caveats


class TestHarness:
    """End-to-end scoring against synthetic ground truth."""

    @pytest.fixture()
    def truth_dir(self, tmp_path: Path) -> Path:
        """Two cities, flat heights, with a strip of unlabeled pixels."""
        root = tmp_path / "gt"
        for stem, value in (("DC_01_01", 10.0), ("DC_01_02", 20.0), ("PHL_0001", 6.0)):
            ndsm, labels = _simple_tile(value)
            _write_truth(root, stem, ndsm, labels)
        return root

    def test_perfect_predictor_scores_zero_everywhere(self, truth_dir: Path) -> None:
        """A predictor handed the truth must score 0, per city and per class."""
        truth = GamusGroundTruth(truth_dir)

        def perfect(stem: str, shape: tuple[int, int]) -> Prediction:
            """Return the ground truth as the prediction."""
            return Prediction(truth.load(stem).ndsm.copy(), "metres", stem)

        report = evaluate(perfect, truth, truth.available(), producer="oracle")
        data = report.to_dict()
        for city in data["per_city"].values():
            assert city["overall"]["rmse"] == pytest.approx(0.0)
            for metrics in city["per_class"].values():
                assert metrics["rmse"] == pytest.approx(0.0)

    def test_known_offset_is_reported_per_class(self, truth_dir: Path) -> None:
        """A +3 m error must appear as RMSE 3 in every class."""
        truth = GamusGroundTruth(truth_dir)

        def offset(stem: str, shape: tuple[int, int]) -> Prediction:
            """Predict truth plus three metres."""
            return Prediction(truth.load(stem).ndsm + 3.0, "metres", stem)

        report = evaluate(offset, truth, truth.available())
        for city in report.to_dict()["per_city"].values():
            assert city["overall"]["rmse"] == pytest.approx(3.0)
            assert city["overall"]["bias"] == pytest.approx(3.0)
            for metrics in city["per_class"].values():
                assert metrics["rmse"] == pytest.approx(3.0)

    def test_cities_are_reported_separately(self, truth_dir: Path) -> None:
        """Per-city is the headline; the cities must not be merged."""
        truth = GamusGroundTruth(truth_dir)
        baseline = ConstantPredictor(value=10.0)
        report = evaluate(baseline.predict, truth, truth.available())
        per_city = report.to_dict()["per_city"]
        assert set(per_city) == {"DC", "PHL"}
        # DC tiles are 10 and 20; PHL is 6. A constant 10 is exact on one DC
        # tile and wrong elsewhere, so the cities must differ.
        assert per_city["DC"]["overall"]["rmse"] != per_city["PHL"]["overall"]["rmse"]

    def test_pooled_number_carries_its_caveat(self, truth_dir: Path) -> None:
        """If a pooled figure exists at all, the warning travels with it."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(10.0).predict, truth, truth.available())
        data = report.to_dict()
        assert data["pooled_all_cities"]["caveat"] == POOLED_CAVEAT
        assert "READ BEFORE QUOTING" in data["pooled_all_cities"]["caveat"]
        assert POOLED_CAVEAT in report.summary()

    def test_unlabeled_pixels_are_excluded_and_counted(self, truth_dir: Path) -> None:
        """Class 0 must not appear in the breakdown, but must be reported."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(10.0).predict, truth, truth.available())
        data = report.to_dict()
        for tile in data["per_tile"]:
            assert "unlabeled" not in tile["per_class"]
            assert tile["unlabeled_pixels"] == 2 * SIZE

    def test_per_tile_results_are_retained(self, truth_dir: Path) -> None:
        """Aggregates alone would hide the failure cases worth finding."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(10.0).predict, truth, truth.available())
        data = report.to_dict()
        assert len(data["per_tile"]) == 3
        assert {t["stem"] for t in data["per_tile"]} == set(truth.available())

    def test_masking_and_provenance_are_recorded(self, truth_dir: Path) -> None:
        """A metric with unstated masking is not reproducible."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(10.0).predict, truth,
                          truth.available(), producer="unit-test")
        data = report.to_dict()
        assert data["masking"]["rule"]["fill_values"] == [-5.0]
        assert data["masking"]["description"]
        assert "total_pixels_removed" in data["masking"]
        assert data["provenance"]["producer"] == "unit-test"
        assert "git_commit" in data["provenance"]["code"]
        assert data["provenance"]["tiles_requested"]

    def test_relative_prediction_is_refused_by_the_harness(self, truth_dir: Path) -> None:
        """The units guard must fire through the harness, not just in isolation."""
        truth = GamusGroundTruth(truth_dir)

        def relative(stem: str, shape: tuple[int, int]) -> Prediction:
            """Return a unitless map, as Stage 1 would."""
            return Prediction(np.zeros(shape, np.float32), "relative", stem)

        with pytest.raises(UnitsError):
            evaluate(relative, truth, truth.available())

    def test_shape_mismatch_is_rejected(self, truth_dir: Path) -> None:
        """A prediction on a different grid cannot be scored pixelwise."""
        truth = GamusGroundTruth(truth_dir)

        def wrong(stem: str, shape: tuple[int, int]) -> Prediction:
            """Return a map of the wrong size."""
            return Prediction(np.zeros((8, 8), np.float32), "metres", stem)

        with pytest.raises(ValidationError, match="does not match ground truth"):
            evaluate(wrong, truth, truth.available())

    def test_empty_tile_list_is_rejected(self, truth_dir: Path) -> None:
        """Evaluating nothing should not silently produce a scorecard."""
        with pytest.raises(ValidationError, match="No tiles"):
            evaluate(ConstantPredictor(1.0).predict, GamusGroundTruth(truth_dir), [])


class TestBaseline:
    """The trivial predictor every method must beat."""

    def test_constant_is_fitted_to_the_masked_mean(self, tmp_path: Path) -> None:
        """The baseline is the mean height over the pixels that count."""
        root = tmp_path / "gt"
        ndsm = np.full((SIZE, SIZE), 12.0, dtype=np.float32)
        labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)
        _write_truth(root, "DC_01_01", ndsm, labels)
        truth = GamusGroundTruth(root)
        baseline = ConstantPredictor.from_tiles(truth, ["DC_01_01"])
        assert baseline.value == pytest.approx(12.0)
        assert "1 tile(s)" in baseline.fitted_on

    def test_fill_pixels_do_not_drag_the_baseline_down(self, tmp_path: Path) -> None:
        """Fitting must use the same masking the scoring uses."""
        root = tmp_path / "gt"
        ndsm = np.full((SIZE, SIZE), 12.0, dtype=np.float32)
        ndsm[:4] = -5.0
        labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)
        _write_truth(root, "DC_01_01", ndsm, labels)
        baseline = ConstantPredictor.from_tiles(GamusGroundTruth(root), ["DC_01_01"])
        assert baseline.value == pytest.approx(12.0), "fill leaked into the fit"

    def test_a_real_method_must_beat_the_baseline(self, tmp_path: Path) -> None:
        """Demonstrates the comparison the baseline exists to enable."""
        root = tmp_path / "gt"
        rng = np.random.default_rng(5)
        ndsm = rng.uniform(0, 30, (SIZE, SIZE)).astype(np.float32)
        labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)
        _write_truth(root, "DC_01_01", ndsm, labels)
        truth = GamusGroundTruth(root)

        baseline = ConstantPredictor.from_tiles(truth, ["DC_01_01"])
        base_report = evaluate(baseline.predict, truth, ["DC_01_01"])

        def good(stem: str, shape: tuple[int, int]) -> Prediction:
            """A method that is close but not perfect."""
            return Prediction(truth.load(stem).ndsm + 0.5, "metres", stem)

        good_report = evaluate(good, truth, ["DC_01_01"])
        base_rmse = base_report.to_dict()["per_city"]["DC"]["overall"]["rmse"]
        good_rmse = good_report.to_dict()["per_city"]["DC"]["overall"]["rmse"]
        assert good_rmse < base_rmse


class TestCli:
    """The command-line surface."""

    def test_baseline_run_writes_a_report(self, tmp_path: Path) -> None:
        """The documented baseline invocation, end to end."""
        root = tmp_path / "gt"
        ndsm, labels = _simple_tile(9.0)
        _write_truth(root, "DC_01_01", ndsm, labels)
        out = tmp_path / "report.json"
        assert run_validation.main([
            "--ground-truth", str(root), "--baseline", "--output", str(out)
        ]) == run_validation.EXIT_OK
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["tiles_evaluated"] == 1
        assert "pooled_all_cities" in data

    def test_missing_ground_truth_exits_non_zero(self, tmp_path: Path) -> None:
        """A bad path is a clean failure, not a traceback."""
        assert run_validation.main([
            "--ground-truth", str(tmp_path / "absent"), "--baseline"
        ]) == run_validation.EXIT_FAILURE

    def test_predictions_require_units(self, tmp_path: Path) -> None:
        """Units must be stated explicitly; there is no safe default."""
        root = tmp_path / "gt"
        ndsm, labels = _simple_tile()
        _write_truth(root, "DC_01_01", ndsm, labels)
        assert run_validation.main([
            "--ground-truth", str(root), "--predictions", str(tmp_path)
        ]) == run_validation.EXIT_FAILURE


class TestCliMaskingFlags:
    """The masking rule must be configurable from the command line.

    A rule that can only be changed by editing source is not, in practice, a
    configurable rule -- and the harness's own contract is that the rule is
    explicit and recorded.
    """

    @pytest.fixture()
    def truth_dir(self, tmp_path: Path) -> Path:
        """One tile with a 10% strip of -5.0 fill."""
        root = tmp_path / "gt"
        ndsm, labels = _simple_tile(9.0)
        ndsm[: SIZE // 10] = -5.0
        _write_truth(root, "DC_01_01", ndsm, labels)
        return root

    def test_fill_values_flag_changes_what_is_masked(
        self, truth_dir: Path, tmp_path: Path
    ) -> None:
        """Disabling the fill list must leave those pixels in the metric."""
        out_default = tmp_path / "a.json"
        run_validation.main(["--ground-truth", str(truth_dir), "--baseline",
                             "--output", str(out_default)])
        default = json.loads(out_default.read_text())
        assert default["masking"]["total_pixels_removed"]["fill_value"] > 0

        out_off = tmp_path / "b.json"
        run_validation.main(["--ground-truth", str(truth_dir), "--baseline",
                             "--fill-values", "--output", str(out_off)])
        disabled = json.loads(out_off.read_text())
        assert disabled["masking"]["rule"]["fill_values"] == []
        assert disabled["masking"]["total_pixels_removed"]["fill_value"] == 0

    def test_rule_flags_are_recorded_in_the_report(
        self, truth_dir: Path, tmp_path: Path
    ) -> None:
        """Whatever rule was used must appear in the machine-readable output."""
        out = tmp_path / "r.json"
        run_validation.main([
            "--ground-truth", str(truth_dir), "--baseline",
            "--exclude-above", "0.35", "--floor-fraction", "0.10",
            "--min-valid-pixels", "500", "--output", str(out),
        ])
        rule = json.loads(out.read_text())["masking"]["rule"]
        assert rule["exclude_tile_if_masked_fraction_above"] == 0.35
        assert rule["mask_tile_min_if_fraction_above"] == 0.10
        assert rule["min_valid_pixels"] == 500


class TestSparseClassCoverage:
    """A per-class metric on a handful of pixels must not be reported.

    Measured on real GAMUS tiles, DC's water class has 7,460 valid pixels
    across 30 tiles (0.03%) and NYC's ground class 0.60%, against 12-24% in the
    other cities. A number computed on that looks like a measurement and is
    not one, so the harness withholds it and reports the coverage instead.
    """

    @pytest.fixture()
    def truth_dir(self, tmp_path: Path) -> Path:
        """Tiles where one class covers almost nothing."""
        root = tmp_path / "gt"
        # Eight tiles so 'building' clears the 100,000-pixel reporting floor
        # while 'water' stays far below it.
        for index in range(8):
            ndsm = np.full((SIZE, SIZE), 8.0, dtype=np.float32)
            labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)  # building
            labels[0, :4] = 4                                  # 4 px of water
            _write_truth(root, f"DC_01_0{index}", ndsm, labels)
        return root

    def test_sparse_class_is_withheld_not_scored(self, truth_dir: Path) -> None:
        """The sparse class gets no rmse, only a coverage statement."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(8.0).predict, truth, truth.available())
        block = report.to_dict()["per_city"]["DC"]
        assert "water" not in block["per_class"], "a 12-pixel class was scored"
        assert "water" in block["insufficient_coverage"]
        entry = block["insufficient_coverage"]["water"]
        assert entry["n_pixels"] == 32
        assert "rmse" not in entry, "withheld cells must carry no metric value"
        assert "minimum" in entry["reason"]

    def test_well_covered_class_is_still_reported(self, truth_dir: Path) -> None:
        """The guard must not suppress classes that do have coverage."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(8.0).predict, truth, truth.available())
        block = report.to_dict()["per_city"]["DC"]
        assert block["per_class"]["building"]["rmse"] == pytest.approx(0.0)
        assert block["per_class"]["building"]["n_tiles_containing"] == 8

    def test_summary_names_withheld_classes(self, truth_dir: Path) -> None:
        """A reader of the text report must see what was not measured."""
        truth = GamusGroundTruth(truth_dir)
        report = evaluate(ConstantPredictor(8.0).predict, truth, truth.available())
        assert "NOT REPORTED" in report.summary()
        assert "water" in report.summary()


class TestTruthStd:
    """Scene relief, reported so a hard scene reads differently from a bad fit."""

    def test_truth_std_matches_numpy(self) -> None:
        """The accumulated moment must equal a direct computation."""
        rng = np.random.default_rng(4)
        truth = rng.normal(10, 6, 5000)
        result = compute_metrics(truth * 0.5, truth)
        assert result.truth_std == pytest.approx(truth.std(), rel=1e-9)
        assert result.pred_std == pytest.approx((truth * 0.5).std(), rel=1e-9)

    def test_rmse_identity_holds_for_an_optimal_affine_fit(self) -> None:
        """RMSE = truth_std * sqrt(1 - r^2), the relationship the UI leans on.

        This is what lets "scene relief" be presented as the score a constant
        predictor would get, and what makes correlation a Stage 1 property
        rather than a calibration result.
        """
        rng = np.random.default_rng(5)
        truth = rng.normal(0, 9, 20000)
        depth = 0.3 * truth + rng.normal(0, 7, 20000)
        slope, intercept = np.polyfit(depth, truth, 1)
        result = compute_metrics(depth * slope + intercept, truth)
        predicted = result.truth_std * np.sqrt(1 - result.correlation ** 2)
        assert result.rmse == pytest.approx(predicted, abs=1e-9)

    def test_constant_predictor_scores_exactly_truth_std(self) -> None:
        """The claim the UI makes verbatim: a constant scores about the relief."""
        rng = np.random.default_rng(6)
        truth = rng.normal(12, 4.5, 8000)
        result = compute_metrics(np.full(truth.size, truth.mean()), truth)
        assert result.rmse == pytest.approx(truth.std(), rel=1e-9)
        # Variance from accumulated moments loses precision to cancellation on a
        # constant field; ~1e-7 m is zero for any purpose here, and the
        # accumulator clamps the negative case so it can never produce a NaN.
        assert result.pred_std == pytest.approx(0.0, abs=1e-5)

    def test_flat_scene_reports_zero_relief_without_nan(self) -> None:
        """A constant reference must not produce NaN through cancellation."""
        result = compute_metrics(np.full(3000, 2.0), np.full(3000, 2.0))
        assert result.truth_std == pytest.approx(0.0, abs=1e-9)
        assert result.correlation is None

    def test_truth_std_reaches_the_report(self) -> None:
        """It must survive serialisation, since the UI reads it from JSON."""
        assert "truth_std" in compute_metrics(
            np.arange(200.0), np.arange(200.0) * 2).to_dict()
