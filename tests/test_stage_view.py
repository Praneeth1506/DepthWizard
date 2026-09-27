"""Tests for the "show the pipeline" view.

What is worth asserting here is not layout, it is the claims. This view exists
to say three things a judge will read off the screen and hold the project to:
which of three very different calibration routes ran, what the numbers in each
stage image mean, and how accurate the result is or is not. Every test below
guards one of those against saying something untrue — in particular against a
relative scene picking up the word "metres" anywhere, and against an SRTM
accuracy ceiling being presented as though it were a measured residual.

The real checkpoint is never loaded. Stage 1 depth arrives as a plain array,
which is all this module ever sees of it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from webapp.stage_view import (
    STAGES_DIRNAME,
    StageViewError,
    build_stage_view,
    calibration_path_of,
    ensure_stage_previews,
    ramp_stops,
)

SIZE = 24


def _claims_metres(text: str) -> bool:
    """Whether a label asserts metres, as opposed to denying them.

    Args:
        text: A user-facing label.

    Returns:
        ``True`` if it says the quantity is in metres without negating it.
    """
    lowered = text.lower()
    if "metre" not in lowered and " m" not in f" {lowered}":
        return False
    return not any(word in lowered for word in ("not ", "no ", "unitless"))


def write_scene(
    root: Path, name: str, heights: np.ndarray, units: str = "metres",
    accuracy: dict | None = None, georeferenced: bool = False,
    calibration: dict | None = None, stage1: np.ndarray | None = None,
) -> Path:
    """Write a minimal scene directory of the shape the exporter produces.

    Args:
        root: Scenes root.
        name: Scene directory name.
        heights: The height grid.
        units: ``"metres"`` or ``"relative"``.
        accuracy: Optional ``accuracy_context`` block.
        georeferenced: Whether to record a CRS.
        calibration: Optional explicit ``calibration`` block.
        stage1: Optional Stage 1 depth to pre-place in ``stages/``.

    Returns:
        The scene directory.
    """
    scene_dir = root / name
    scene_dir.mkdir(parents=True)
    heights.astype("<f4").tofile(scene_dir / "height.bin")
    Image.fromarray(
        np.zeros((heights.shape[0], heights.shape[1], 3), dtype=np.uint8), mode="RGB",
    ).save(scene_dir / "texture.png")
    meta = {
        "schema_version": "1.0",
        "name": f"Test scene {name}",
        "width": int(heights.shape[1]),
        "height": int(heights.shape[0]),
        "units": units,
        "units_label": "m" if units == "metres" else "relative",
        "is_metric": units == "metres",
        "height_file": "height.bin",
        "texture_file": "texture.png",
        "accuracy_context": accuracy,
        "pixel_size_m": 0.33,
    }
    if georeferenced:
        meta["georeferencing"] = {"crs": "EPSG:32632", "crs_label": "EPSG:32632"}
    if calibration:
        meta["calibration"] = calibration
    (scene_dir / "scene.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if stage1 is not None:
        (scene_dir / STAGES_DIRNAME).mkdir()
        np.save(scene_dir / STAGES_DIRNAME / "stage1_depth.npy",
                stage1.astype(np.float32))
    return scene_dir


@pytest.fixture()
def depth() -> np.ndarray:
    """A small relative depth map with a clear range."""
    grid = np.linspace(10.0, 90.0, SIZE * SIZE, dtype=np.float32)
    return grid.reshape(SIZE, SIZE)


class TestCalibrationPath:
    """Which of the three Stage 2 routes a scene took."""

    def test_unitless_output_is_the_uncalibrated_branch(self) -> None:
        """Relative units can only mean nothing was fitted."""
        assert calibration_path_of({"units": "relative"}) == "none"

    def test_a_ceiling_figure_means_srtm(self) -> None:
        """Only the SRTM path reports an a-priori ceiling."""
        meta = {"units": "metres",
                "accuracy_context": {"rmse": 16.0,
                                     "source": "SRTM vertical accuracy ceiling"}}
        assert calibration_path_of(meta) == "srtm"

    def test_a_measured_residual_means_control_points(self) -> None:
        """Only the GCP path is scored against supplied reference heights."""
        meta = {"units": "metres",
                "accuracy_context": {
                    "rmse": 1.52,
                    "source": "measured against the supplied reference heights"}}
        assert calibration_path_of(meta) == "gcp"

    def test_georeferencing_decides_when_no_figure_was_recorded(self) -> None:
        """The pipeline's own branch point is the fallback."""
        assert calibration_path_of(
            {"units": "metres", "georeferencing": {"crs": "EPSG:4326"}}) == "srtm"
        assert calibration_path_of({"units": "metres"}) == "gcp"

    def test_an_explicit_path_wins(self) -> None:
        """A scene that states its route is believed over the derivation."""
        meta = {"units": "metres", "calibration": {"path": "srtm"}}
        assert calibration_path_of(meta) == "srtm"


class TestStageImages:
    """Generating the two colourised stage images."""

    def test_stage2_is_always_derivable_from_the_height_grid(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """The heights are on disk by definition, so this image always exists."""
        scene = write_scene(tmp_path, "s", depth * 2.0 + 5.0)
        images = ensure_stage_previews(scene)
        assert images["stage2"]["low"] == pytest.approx(25.0)
        assert images["stage2"]["high"] == pytest.approx(185.0)
        assert (scene / STAGES_DIRNAME / "stage2_height.png").is_file()

    def test_stage1_is_unavailable_rather_than_substituted(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """A missing depth array must not be quietly replaced by the heights.

        The Stage 2 image would render perfectly well in its place and nobody
        would notice, which is exactly why it must not: the whole view exists
        to draw the distinction between the two.
        """
        scene = write_scene(tmp_path, "s", depth)
        images = ensure_stage_previews(scene)
        assert images["stage1"] is None
        assert not (scene / STAGES_DIRNAME / "stage1_depth.png").exists()

        view = build_stage_view(scene)
        step = next(s for s in view["steps"] if s["key"] == "stage1")
        assert step["image"] is None
        assert "not on disk" in step["unavailable"]

    def test_a_live_upload_stage1_is_recovered_from_its_job_directory(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """An upload keeps its Stage 1 artifacts, so the runner needs no change."""
        scenes = tmp_path / "scenes"
        uploads = tmp_path / "uploads"
        scene = write_scene(scenes, "job123", depth * 3.0)
        stage1 = uploads / "job123" / "stage1"
        stage1.mkdir(parents=True)
        np.save(stage1 / "upload_depth.npy", depth)

        images = ensure_stage_previews(scene, uploads_root=uploads)
        assert images["stage1"]["low"] == pytest.approx(10.0)
        assert images["stage1"]["high"] == pytest.approx(90.0)

    def test_masked_pixels_are_not_drawn_as_low_ground(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """NaN must read as absent, not as the ramp's darkest colour."""
        holed = depth.copy()
        holed[0, 0] = np.nan
        scene = write_scene(tmp_path, "s", holed)
        ensure_stage_previews(scene)
        pixels = np.asarray(Image.open(scene / STAGES_DIRNAME / "stage2_height.png"))
        assert tuple(pixels[0, 0]) == (64, 68, 74)
        assert tuple(pixels[0, 1]) != (64, 68, 74)

    def test_the_ranges_are_cached_beside_the_images(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """A second request must not recompute a 2500 px scene's images."""
        scene = write_scene(tmp_path, "s", depth, stage1=depth)
        ensure_stage_previews(scene)
        sidecar = scene / STAGES_DIRNAME / "stages.json"
        assert sidecar.is_file()
        cached = json.loads(sidecar.read_text(encoding="utf-8"))
        assert cached["stage1"]["high"] == pytest.approx(90.0)
        # Deliberately not scene.json: the runner amends that file from the
        # worker thread, and a request handler must not be able to race it.
        assert "stages" not in json.loads(
            (scene / "scene.json").read_text(encoding="utf-8"))


class TestWhatTheViewClaims:
    """The sentences and figures a judge reads off the screen."""

    def test_a_relative_scene_never_says_metres(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """The one claim this project may never make about unlabelled imagery."""
        scene = write_scene(tmp_path, "s", depth, units="relative", stage1=depth)
        view = build_stage_view(scene)
        stage2 = next(s for s in view["steps"] if s["key"] == "stage2")
        assert "unitless" in stage2["range"]["units_label"]
        assert "NOT metres" in stage2["range"]["units_label"]
        assert view["calibration"]["path"] == "none"
        assert view["units_label"] == "relative"
        assert view["is_metric"] is False
        # Every field that labels a quantity, checked individually. A blanket
        # search of the payload is no good here: the prose legitimately uses the
        # word to say this scene could *not* be scored in metres, and a test
        # that forbids the word outright would forbid saying so.
        labelling = [
            view["units_label"],
            view["accuracy"]["headline"],
            *(s["range"]["units_label"] for s in view["steps"] if s["range"]),
            *(s["range"]["quantity"] for s in view["steps"] if s["range"]),
            *(s["title"] for s in view["steps"]),
        ]
        for label in labelling:
            assert not _claims_metres(label), label

    def test_both_ranges_are_stated_for_a_calibrated_scene(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """The unitless range and the metric one, which is the whole point.

        The two images are pixel-identical whenever the fit is non-degenerate,
        so the ranges underneath them are the only visible evidence that
        calibration did anything at all.
        """
        scene = write_scene(
            tmp_path, "s", depth * 0.1 + 1.0, stage1=depth,
            accuracy={"rmse": 1.52,
                      "source": "measured against the supplied reference heights"})
        view = build_stage_view(scene)
        ranges = {s["key"]: s["range"] for s in view["steps"] if s["range"]}
        assert ranges["stage1"]["units_label"] == "unitless"
        assert ranges["stage1"]["text"] == "relative depth: 10.0 to 90.0, unitless"
        assert ranges["stage2"]["units_label"] == "m"
        assert ranges["stage2"]["text"] == "height: 2.00 to 10.0, m"

    def test_a_measured_figure_and_a_ceiling_do_not_read_alike(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """An SRTM ceiling was never checked against anything, and must say so."""
        measured = build_stage_view(write_scene(
            tmp_path, "measured", depth,
            accuracy={"rmse": 1.52,
                      "source": "measured against the supplied reference heights"},
        ))["accuracy"]
        ceiling = build_stage_view(write_scene(
            tmp_path, "ceiling", depth, georeferenced=True,
            accuracy={"rmse": 16.0,
                      "source": "SRTM vertical accuracy ceiling "
                                "(not a measured fit residual)"},
        ))["accuracy"]

        assert measured["kind"] == "measured"
        assert "RMSE 1.52 m" in measured["headline"]
        assert "not a tolerance" in measured["detail"]

        assert ceiling["kind"] == "ceiling"
        assert "ceiling" in ceiling["headline"].lower()
        assert "not a measured result" in ceiling["headline"]
        assert "never checked against independent data" in ceiling["detail"]

    def test_a_missing_figure_is_a_blank_not_a_zero(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """No reference data means unknown error, which is not an error of zero."""
        view = build_stage_view(write_scene(tmp_path, "s", depth, units="relative"))
        assert view["accuracy"]["kind"] == "none"
        assert view["accuracy"]["value"] is None
        assert "not a zero" in view["accuracy"]["detail"]

    def test_scene_specific_caveats_are_carried_through(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """A scene whose calibration lost to a baseline has to be able to say so."""
        note = "did not beat a constant-height baseline"
        view = build_stage_view(write_scene(
            tmp_path, "s", depth, georeferenced=True,
            calibration={"path": "srtm", "caveats": [note]},
        ))
        assert view["calibration"]["caveats"] == [note]

    def test_slope_is_declared_unvalidated(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """Slope accuracy has never been measured, and silence would imply it had."""
        view = build_stage_view(write_scene(tmp_path, "s", depth))
        assert "unvalidated" in view["slope_note"]

    def test_four_steps_in_pipeline_order(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """Input, Stage 1, Stage 2, Stage 3 — numbered as the pipeline runs."""
        view = build_stage_view(write_scene(tmp_path, "s", depth, stage1=depth))
        assert [s["key"] for s in view["steps"]] == [
            "input", "stage1", "stage2", "stage3"]
        assert [s["number"] for s in view["steps"]] == [1, 2, 3, 4]
        assert view["steps"][0]["image"].endswith("/texture.png")
        assert view["steps"][3]["viewer_url"] == "/viewer/?scene=s"


class TestFailureModes:
    """What happens when a scene is not what it claims to be."""

    def test_a_directory_with_no_metadata_is_refused(self, tmp_path: Path) -> None:
        """An empty directory must not render as an empty pipeline."""
        (tmp_path / "hollow").mkdir()
        with pytest.raises(StageViewError, match="scene.json"):
            build_stage_view(tmp_path / "hollow")

    def test_a_truncated_height_grid_is_refused(
        self, tmp_path: Path, depth: np.ndarray,
    ) -> None:
        """Reshaping a short read would silently draw the wrong picture."""
        scene = write_scene(tmp_path, "s", depth)
        (scene / "height.bin").write_bytes(b"\x00" * 16)
        with pytest.raises(StageViewError, match="expected"):
            build_stage_view(scene)

    def test_an_all_nan_grid_reports_itself_rather_than_crashing(
        self, tmp_path: Path,
    ) -> None:
        """No finite values means no image, stated plainly."""
        scene = write_scene(tmp_path, "s", np.full((SIZE, SIZE), np.nan, np.float32))
        view = build_stage_view(scene)
        stage2 = next(s for s in view["steps"] if s["key"] == "stage2")
        assert stage2["image"] is None
        assert "no finite values" in stage2["unavailable"]


class TestScaleBar:
    """The colour bar beside each image."""

    def test_stops_come_from_the_ramp_the_png_was_drawn_with(self) -> None:
        """A bar showing a different ramp would misstate what the colours mean."""
        from stage1_depth.colormaps import COLORMAPS

        stops = ramp_stops("viridis", count=5)
        assert len(stops) == 5
        first = COLORMAPS["viridis"][0]
        last = COLORMAPS["viridis"][255]
        assert stops[0] == f"#{first[0]:02x}{first[1]:02x}{first[2]:02x}"
        assert stops[-1] == f"#{last[0]:02x}{last[1]:02x}{last[2]:02x}"
