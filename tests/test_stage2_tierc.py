"""Tests for Stage 2 Tier C (GCP anchoring).

The most important test in this file is
:meth:`TestNoCircularity.test_fitting_points_are_never_scored`. Tier C fits a
transform on a few pixels and is then scored on the rest; if any fitting pixel
leaks into the scored set, the metric is partly measuring the transform against
the very data that chose it. With 5 anchors on a megapixel tile the numerical
effect is tiny, which is exactly why it needs a test rather than an eyeball --
the same code path with dense anchors would silently produce a spectacular and
meaningless result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stage2_calibration import (
    AffineFitter,
    GCPCalibrator,
    InsufficientAnchorsError,
    NotGeoreferencedError,
    PolynomialFitter,
    RobustAffineFitter,
    SRTMCalibrator,
    get_fitter,
    sample_anchors,
)
from stage2_calibration.evaluate import evaluate_gcp
from validation import GamusGroundTruth, MaskRule, apply_mask

SIZE = 256


def _depth_field(seed: int = 0) -> np.ndarray:
    """A relative-depth-like field with structure at several scales."""
    rng = np.random.default_rng(seed)
    rows = np.linspace(0, 1, SIZE)[:, None]
    cols = np.linspace(0, 1, SIZE)[None, :]
    field = 40.0 + 60.0 * rows + 30.0 * cols
    field += 10.0 * np.sin(6 * np.pi * cols) * np.cos(4 * np.pi * rows)
    field += rng.normal(0, 0.5, (SIZE, SIZE))
    return field.astype(np.float32)


def _make_case(
    root: Path, stem: str, scale: float = 0.35, offset: float = -18.0,
    fill_rows: int = 0,
) -> np.ndarray:
    """Write a tile whose truth is an exact affine function of its depth.

    Returns:
        The relative-depth array written for the tile.
    """
    gt = root / "gt"
    depth_dir = root / "depth"
    gt.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    depth = _depth_field(abs(hash(stem)) % 1000)
    truth = (depth * scale + offset).astype(np.float32)
    labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)
    labels[: SIZE // 4] = 1
    labels[SIZE // 4 : SIZE // 2] = 6
    if fill_rows:
        truth[:fill_rows] = -5.0

    np.save(gt / f"{stem}_ndsm.npy", truth)
    np.save(gt / f"{stem}_labels.npy", labels)
    np.save(depth_dir / f"{stem}_depth.npy", depth)
    return depth


class TestFitters:
    """Known-answer checks on the fitting methods."""

    def test_affine_recovers_an_exact_transform(self) -> None:
        """A clean affine relationship must come back exactly."""
        x = np.linspace(40, 180, 60)
        transform = AffineFitter().fit(x, 2.5 * x - 90.0)
        assert transform.coefficients[0] == pytest.approx(2.5, rel=1e-9)
        assert transform.coefficients[1] == pytest.approx(-90.0, abs=1e-7)

    def test_robust_fitter_survives_outliers_that_break_least_squares(self) -> None:
        """A few bad anchors must not drag the fit.

        With 5-10 GCPs one anchor on a rooftop is a large share of the
        evidence, so this is the realistic failure mode, not a corner case.
        """
        x = np.linspace(40, 180, 60)
        y = 2.5 * x - 90.0
        contaminated = y.copy()
        contaminated[:6] += 300.0

        plain = AffineFitter().fit(x, contaminated).coefficients[0]
        robust = RobustAffineFitter().fit(x, contaminated).coefficients[0]
        assert abs(robust - 2.5) < abs(plain - 2.5) / 5
        assert robust == pytest.approx(2.5, rel=1e-6)

    def test_too_few_anchors_is_refused(self) -> None:
        """Fitting must fail loudly rather than extrapolate from one point."""
        with pytest.raises(InsufficientAnchorsError, match="at least"):
            AffineFitter().fit(np.array([1.0]), np.array([2.0]))

    def test_constant_depth_falls_back_to_an_offset(self) -> None:
        """Zero depth variance makes scale unidentifiable; don't divide by it."""
        transform = AffineFitter().fit(np.full(20, 7.0), np.full(20, 3.0))
        assert transform.coefficients[0] == 0.0
        assert transform.coefficients[1] == pytest.approx(3.0)
        assert "degenerate" in transform.diagnostics

    def test_polynomial_fits_a_quadratic_relationship(self) -> None:
        """The registry's non-linear option must actually be non-linear."""
        x = np.linspace(1, 10, 40)
        transform = PolynomialFitter(degree=2).fit(x, 2.0 * x**2 - 3.0 * x + 1.0)
        assert transform.coefficients[0] == pytest.approx(2.0, rel=1e-6)

    def test_registry_exposes_named_fitters(self) -> None:
        """Swapping the method must not require touching the calibrator."""
        assert get_fitter("affine").name == "affine"
        assert get_fitter("robust_affine").name == "robust_affine"
        with pytest.raises(Exception, match="Unknown fitter"):
            get_fitter("not_a_fitter")


class TestAnchors:
    """Anchor selection, including the fill-exclusion requirement."""

    def test_anchors_never_land_on_masked_fill(self) -> None:
        """One anchor on a -5.000 fill pixel would poison the whole fit."""
        eligible = np.ones((SIZE, SIZE), dtype=bool)
        eligible[:64] = False
        for strategy in ("random", "stratified", "grid"):
            anchors = sample_anchors(eligible, 40, strategy, seed=3)
            assert not (anchors.mask & ~eligible).any()
            assert anchors.rows.min() >= 64

    @pytest.mark.parametrize("strategy", ["random", "stratified", "grid"])
    def test_requested_count_is_selected(self, strategy: str) -> None:
        """Every strategy must return what was asked for."""
        eligible = np.ones((SIZE, SIZE), dtype=bool)
        assert len(sample_anchors(eligible, 25, strategy, seed=1)) == 25

    def test_same_seed_reproduces_the_same_anchors(self) -> None:
        """A run must be reproducible from its recorded seed."""
        eligible = np.ones((SIZE, SIZE), dtype=bool)
        first = sample_anchors(eligible, 20, "stratified", seed=7)
        second = sample_anchors(eligible, 20, "stratified", seed=7)
        assert np.array_equal(first.rows, second.rows)
        assert np.array_equal(first.cols, second.cols)

    def test_stratified_spreads_more_evenly_than_random(self) -> None:
        """The reason the strategy is configurable at all.

        Random sampling clusters by chance; with few GCPs a clustered sample
        describes one corner of a scene rather than the scene.
        """
        eligible = np.ones((512, 512), dtype=bool)
        gaps = {"random": [], "stratified": []}
        for seed in range(30):
            for strategy in gaps:
                anchors = sample_anchors(eligible, 9, strategy, seed=seed)
                # Largest empty quadrant count: how much of the scene is unseen.
                quadrants = {(int(r > 256), int(c > 256))
                             for r, c in zip(anchors.rows, anchors.cols, strict=True)}
                gaps[strategy].append(4 - len(quadrants))
        assert np.mean(gaps["stratified"]) < np.mean(gaps["random"])

    def test_too_few_eligible_pixels_is_refused(self) -> None:
        """Asking for more anchors than exist must fail, not silently shrink."""
        eligible = np.zeros((32, 32), dtype=bool)
        eligible[0, :5] = True
        with pytest.raises(InsufficientAnchorsError, match="eligible"):
            sample_anchors(eligible, 25, "random")


class TestNoCircularity:
    """Fitting pixels must never be scored. This is the whole ballgame."""

    @pytest.fixture()
    def case(self, tmp_path: Path) -> Path:
        """Three tiles with an exact affine truth/depth relationship."""
        for index in range(3):
            _make_case(tmp_path, f"DC_01_0{index}")
        return tmp_path

    def test_fitting_points_are_never_scored(self, case: Path) -> None:
        """The anchors used to fit must be absent from the scored pixels."""
        truth = GamusGroundTruth(case / "gt")
        calibrator = GCPCalibrator(n_anchors=50, strategy="stratified")
        result = evaluate_gcp(case / "depth", truth, truth.available(), calibrator)

        for tile_result in result.report.tiles:
            anchors = result.calibrations[tile_result.stem].anchor_mask
            overlap = int((tile_result.mask.valid & anchors).sum())
            assert overlap == 0, (
                f"{tile_result.stem}: {overlap} fitting pixel(s) were scored"
            )

    def test_every_anchor_is_accounted_for_in_the_report(self, case: Path) -> None:
        """The exclusion must be visible, not silent."""
        truth = GamusGroundTruth(case / "gt")
        calibrator = GCPCalibrator(n_anchors=50)
        result = evaluate_gcp(case / "depth", truth, truth.available(), calibrator)
        removed = result.report.to_dict()["masking"]["total_pixels_removed"]
        assert removed["fitting_points"] == 50 * 3

    def test_harness_rejects_a_leaking_exclusion(self, case: Path) -> None:
        """If the exclusion is wrong, scoring must abort rather than proceed.

        Simulates the bug this guard exists to catch: a calibrator that
        reports no fitting pixels while having used some.
        """
        from validation import Prediction, ValidationError, evaluate

        truth = GamusGroundTruth(case / "gt")
        stems = truth.available()

        def predictor(stem: str, shape: tuple[int, int]) -> Prediction:
            """Return a trivial metric prediction."""
            return Prediction(np.zeros(shape, np.float32), "metres", stem)

        leaking = np.zeros((SIZE, SIZE), dtype=bool)
        leaking[10, 10] = True  # a pixel that is NOT removed by any rule

        with pytest.raises(ValidationError, match="circular"):
            # Deliberately hand the harness an exclusion mask it cannot honour,
            # by monkeypatching apply_mask to ignore it.
            import validation.harness as harness_module

            original = harness_module.apply_mask
            harness_module.apply_mask = (
                lambda t, lab, rule, extra=None: original(t, lab, rule, None)
            )
            try:
                evaluate(predictor, truth, stems, MaskRule(),
                         exclude_pixels=lambda stem: leaking)
            finally:
                harness_module.apply_mask = original


class TestEndToEnd:
    """Known-answer behaviour of the whole tier."""

    def test_exact_affine_truth_is_recovered_on_held_out_pixels(
        self, tmp_path: Path
    ) -> None:
        """If truth really is affine in depth, Tier C must nail it.

        This is the sanity check that the plumbing is right: anchors sampled,
        transform fitted, applied tile-wide, scored on the other pixels.
        """
        _make_case(tmp_path, "DC_01_00", scale=0.35, offset=-18.0)
        truth = GamusGroundTruth(tmp_path / "gt")
        result = evaluate_gcp(
            tmp_path / "depth", truth, ["DC_01_00"],
            GCPCalibrator(n_anchors=25, fitter_name="affine"),
        )
        city = result.report.to_dict()["per_city"]["DC"]
        assert city["overall"]["rmse"] < 0.01
        assert city["overall"]["correlation"] == pytest.approx(1.0, abs=1e-6)
        transform = result.calibrations["DC_01_00"].transform
        assert transform.coefficients[0] == pytest.approx(0.35, rel=1e-4)

    def test_anchors_avoid_fill_in_a_real_masking_run(self, tmp_path: Path) -> None:
        """Fill rows must be excluded from the eligible region end to end."""
        _make_case(tmp_path, "DC_01_00", fill_rows=32)
        truth = GamusGroundTruth(tmp_path / "gt")
        tile = truth.load("DC_01_00")
        eligible = apply_mask(tile.ndsm, None, MaskRule()).valid
        assert not eligible[:32].any(), "fill rows should be ineligible"

        result = evaluate_gcp(
            tmp_path / "depth", truth, ["DC_01_00"], GCPCalibrator(n_anchors=30)
        )
        anchors = result.calibrations["DC_01_00"].anchors
        assert anchors.rows.min() >= 32, "an anchor landed on fill"

    def test_stage1_config_is_carried_into_provenance(self, tmp_path: Path) -> None:
        """Tile size changes Stage 1 values, so runs are only comparable with it."""
        import json

        _make_case(tmp_path, "DC_01_00")
        (tmp_path / "depth" / "DC_01_00_stage1.json").write_text(
            json.dumps({"config": {"max_tile_size": 1024, "overlap": 128}}),
            encoding="utf-8")
        truth = GamusGroundTruth(tmp_path / "gt")
        result = evaluate_gcp(
            tmp_path / "depth", truth, ["DC_01_00"], GCPCalibrator(n_anchors=10)
        )
        configs = result.report.to_dict()["provenance"]["stage1_configs_seen"]
        assert configs and configs[0]["max_tile_size"] == 1024

    def test_calibrator_config_is_recorded(self, tmp_path: Path) -> None:
        """A number without the config that produced it is not reproducible."""
        _make_case(tmp_path, "DC_01_00")
        truth = GamusGroundTruth(tmp_path / "gt")
        result = evaluate_gcp(
            tmp_path / "depth", truth, ["DC_01_00"],
            GCPCalibrator(n_anchors=15, strategy="grid", fitter_name="robust_affine"),
            split_name="val",
        )
        stage2 = result.report.to_dict()["provenance"]["stage2"]
        assert stage2["n_anchors"] == 15
        assert stage2["strategy"] == "grid"
        assert stage2["fitter"] == "robust_affine"
        assert result.report.to_dict()["provenance"]["split_evaluated"] == "val"


class TestSRTMPath:
    """The path that cannot be validated on GAMUS."""

    def test_refuses_non_georeferenced_input(self) -> None:
        """Every GAMUS tile hits this, and the message must explain why."""
        with pytest.raises(NotGeoreferencedError) as excinfo:
            SRTMCalibrator().calibrate(np.zeros((8, 8)), None, None, "DC_01_25")
        assert "no overlapping SRTM tile" in str(excinfo.value)
        assert excinfo.value.remedy and "GCP path" in excinfo.value.remedy

    def test_declares_its_accuracy_ceiling(self) -> None:
        """No result from this path may ever imply sub-metre accuracy."""
        payload = SRTMCalibrator().to_dict()
        # Whatever the default source is, a ceiling must be declared and it must
        # be far above sub-metre. GLO-30's 4 m is the default since 2026-09-27.
        assert payload["accuracy_ceiling_m"] == 4.0
        assert payload["accuracy_ceiling_m"] >= 1.0
        # This path is now built; the detailed behaviour lives in
        # tests/test_stage2_srtm.py.
        assert payload["implemented"] is True


class TestInvertedFitGuard:
    """An inverted fit must never ship.

    Observed on 5 of 45 val tiles: the fitted scale came out negative, mapping
    greater relative depth to lower height. Rendered, that turns roofs into
    pits. The root cause is an open issue; this guard only stops it shipping.
    """

    def test_inverted_transform_is_detected(self) -> None:
        """is_inverted must key on the mapping, not on a coefficient's sign."""
        from stage2_calibration import FittedTransform

        rising = FittedTransform("affine", (0.3, -10.0), 10, 10, {})
        falling = FittedTransform("affine", (-0.3, 40.0), 10, 10, {})
        assert not rising.is_inverted((40.0, 180.0))
        assert falling.is_inverted((40.0, 180.0))

    def test_inverted_fit_falls_back_to_a_constant(self, tmp_path: Path) -> None:
        """A tile whose truth is anti-correlated with depth must not invert."""
        gt = tmp_path / "gt"
        depth_dir = tmp_path / "depth"
        gt.mkdir(parents=True)
        depth_dir.mkdir(parents=True)

        depth = _depth_field(1)
        truth = (-0.4 * depth + 90.0).astype(np.float32)   # deliberately inverted
        labels = np.full((SIZE, SIZE), 3, dtype=np.uint8)
        np.save(gt / "DC_09_09_ndsm.npy", truth)
        np.save(gt / "DC_09_09_labels.npy", labels)
        np.save(depth_dir / "DC_09_09_depth.npy", depth)

        truth_source = GamusGroundTruth(gt)
        tile = truth_source.load("DC_09_09")
        eligible = apply_mask(tile.ndsm, None, MaskRule()).valid
        calibration = GCPCalibrator(n_anchors=30).calibrate(
            depth, tile.ndsm, eligible, "DC_09_09"
        )

        assert calibration.fallback_reason is not None
        assert "inverted" in calibration.fallback_reason
        assert calibration.transform.kind.endswith("constant_fallback")
        assert calibration.transform.coefficients[0] == 0.0
        # Constant to float32 precision: polyval over a megapixel of a large
        # constant leaves ~1e-5 of rounding, which is not structure.
        assert calibration.height_map.std() < 1e-3
        assert calibration.height_map.min() == pytest.approx(
            calibration.height_map.max(), abs=1e-3
        )

    def test_normal_fit_is_left_alone(self, tmp_path: Path) -> None:
        """The guard must not fire on a healthy fit."""
        _make_case(tmp_path, "DC_01_00", scale=0.35, offset=-18.0)
        truth_source = GamusGroundTruth(tmp_path / "gt")
        tile = truth_source.load("DC_01_00")
        depth = np.load(tmp_path / "depth" / "DC_01_00_depth.npy")
        eligible = apply_mask(tile.ndsm, None, MaskRule()).valid
        calibration = GCPCalibrator(n_anchors=30).calibrate(
            depth, tile.ndsm, eligible, "DC_01_00"
        )
        assert calibration.fallback_reason is None
        assert calibration.transform.coefficients[0] == pytest.approx(0.35, rel=1e-4)

    def test_fallback_is_visible_in_the_record(self, tmp_path: Path) -> None:
        """A substituted transform must be auditable, not silent."""
        from stage2_calibration import FittedTransform
        from stage2_calibration.anchors import sample_anchors
        from stage2_calibration.gcp import GCPCalibration

        anchors = sample_anchors(np.ones((8, 8), bool), 4, "random")
        record = GCPCalibration(
            np.zeros((8, 8), np.float32),
            FittedTransform("affine+constant_fallback", (0.0, 5.0), 4, 4, {}),
            anchors, "DC_01_00", fallback_reason="inverted",
        ).to_dict()
        assert record["fallback_reason"] == "inverted"


class TestAnchorSeedStability:
    """Anchor selection must be reproducible across processes.

    The original implementation seeded from ``hash((seed, stem))``. Python
    randomises string hashing per process, so identical commands drew different
    anchors on every run — which quietly broke the reproducibility this class
    documents, and meant a recorded seed could not be regenerated from the
    config. Caught while diagnosing a correlation figure, not by any test.
    """

    def test_seed_is_stable_for_a_given_tile(self) -> None:
        """The same configuration and tile must always give the same seed."""
        calibrator = GCPCalibrator(n_anchors=10, seed=0)
        assert calibrator._seed_for("DC_01_25") == calibrator._seed_for("DC_01_25")

    def test_seed_matches_a_known_value(self) -> None:
        """Pinned so a future refactor cannot silently re-randomise it.

        The value is whatever CRC32 gives; what matters is that it is fixed
        rather than process-dependent.
        """
        import zlib

        expected = zlib.crc32(b"0:DC_01_25") & 0x7FFFFFFF
        assert GCPCalibrator(seed=0)._seed_for("DC_01_25") == expected

    def test_different_tiles_get_different_seeds(self) -> None:
        """Every tile must not share one anchor layout."""
        calibrator = GCPCalibrator(seed=0)
        seeds = {calibrator._seed_for(f"DC_01_{i:02d}") for i in range(20)}
        assert len(seeds) == 20

    def test_seed_parameter_still_changes_the_draw(self) -> None:
        """The configured seed must remain a real control."""
        assert GCPCalibrator(seed=0)._seed_for("x") != GCPCalibrator(seed=1)._seed_for("x")

    def test_repeated_calibration_selects_identical_anchors(
        self, tmp_path: Path
    ) -> None:
        """The end-to-end guarantee: same inputs, same control points."""
        _make_case(tmp_path, "DC_01_00")
        truth_source = GamusGroundTruth(tmp_path / "gt")
        tile = truth_source.load("DC_01_00")
        depth = np.load(tmp_path / "depth" / "DC_01_00_depth.npy")
        eligible = apply_mask(tile.ndsm, None, MaskRule()).valid

        first = GCPCalibrator(n_anchors=20).calibrate(
            depth, tile.ndsm, eligible, "DC_01_00")
        second = GCPCalibrator(n_anchors=20).calibrate(
            depth, tile.ndsm, eligible, "DC_01_00")
        assert np.array_equal(first.anchors.rows, second.anchors.rows)
        assert np.array_equal(first.anchors.cols, second.anchors.cols)
        assert first.transform.coefficients == second.transform.coefficients
