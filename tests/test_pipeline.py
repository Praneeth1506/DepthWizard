"""Pipeline and CLI tests that run without the real checkpoint.

A stand-in model replaces Depth Anything V2 so the whole orchestration —
per-image sequencing, output writing, metadata, batch error handling, exit
codes — is covered in under a second and with no network access. The real
checkpoint is exercised separately in ``tests/test_end_to_end.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from stage1_depth import pipeline as pipeline_module
from stage1_depth.config import Stage1Config
from stage1_depth.depth_model import RESAMPLE_ALIGN_CORNERS, RESAMPLE_MODE
from stage1_depth.device import DeviceInfo, select_device
from stage1_depth.errors import InputError, UnreadableImageError
from stage1_depth.interfaces import DepthMapHandoff
from stage1_depth.pipeline import process_image, run_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_stage1  # noqa: E402  (needs the path entry above)


class StubDepthModel:
    """A deterministic stand-in for :class:`~stage1_depth.depth_model.DepthAnythingV2`.

    Returns a smooth function of position plus the tile's mean brightness, and
    applies a per-tile random scale and shift. That last part matters: it
    reproduces the property that makes stitching hard — each forward pass of a
    relative-depth model has its own arbitrary scale — so these tests exercise
    the alignment path rather than a convenient fiction where every tile agrees.

    Attributes:
        calls: Number of tiles predicted, so tests can assert on tile counts.
    """

    def __init__(self, config: Stage1Config, device: DeviceInfo) -> None:
        """Record the config and device the pipeline would have used."""
        self.config = config
        self.device = device
        self.calls = 0
        self._rng = np.random.default_rng(11)

    def predict_tile(self, rgb_tile: np.ndarray) -> np.ndarray:
        """Return a plausible relative-depth tile for a uint8 RGB tile."""
        assert rgb_tile.dtype == np.uint8 and rgb_tile.ndim == 3
        self.calls += 1
        height, width = rgb_tile.shape[:2]
        rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        cols = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        surface = rows + cols + rgb_tile.mean(axis=2) / 255.0
        scale = float(self._rng.uniform(0.8, 1.25))
        shift = float(self._rng.uniform(-2.0, 2.0))
        return (surface * scale + shift).astype(np.float32)

    def provenance(self) -> dict[str, Any]:
        """Return provenance in the same shape the real model reports."""
        return {
            "model_id": "stub/depth-model",
            "model_size": self.config.model_size,
            "huggingface_repo": "stub/depth-model",
            "huggingface_revision_sha": None,
            "huggingface_revision_source": None,
            "parameter_count": 0,
            # Mirrors the real model's contract. The constants are imported
            # rather than copied so the stub cannot drift from what actually
            # runs and quietly weaken the sidecar tests.
            "tile_resample": {
                "mode": RESAMPLE_MODE,
                "align_corners": RESAMPLE_ALIGN_CORNERS,
            },
            "image_processor": {"stub": True},
        }


@pytest.fixture()
def config() -> Stage1Config:
    """Return a fast config: small checkpoint name, CPU, small tiles."""
    return Stage1Config(model_size="small", device="cpu", max_tile_size=128, overlap=32)


@pytest.fixture()
def device() -> DeviceInfo:
    """Return a CPU device, resolved the same way the pipeline resolves it."""
    return select_device("cpu")


@pytest.fixture()
def model(config: Stage1Config, device: DeviceInfo) -> StubDepthModel:
    """Return the stand-in model shared by a test."""
    return StubDepthModel(config, device)


def _write_png(path: Path, height: int = 64, width: int = 64) -> Path:
    """Write a deterministic RGB PNG."""
    rng = np.random.default_rng(3)
    Image.fromarray(
        rng.integers(0, 256, (height, width, 3), dtype=np.uint8), mode="RGB"
    ).save(path)
    return path


def _write_geotiff(path: Path, height: int = 64, width: int = 64) -> Path:
    """Write a deterministic georeferenced RGB GeoTIFF."""
    rng = np.random.default_rng(4)
    array = rng.integers(0, 256, (3, height, width), dtype=np.uint8)
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width, count=3,
        dtype="uint8", crs=CRS.from_string("EPSG:32643"),
        transform=from_origin(300000.0, 1500000.0, 0.5, 0.5),
    ) as dataset:
        dataset.write(array)
    return path


class TestProcessImage:
    """Per-image behaviour."""

    def test_writes_expected_artifacts_for_a_png(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """A non-georeferenced input gets npy, preview and sidecar — no GeoTIFF."""
        source = _write_png(tmp_path / "scene.png")
        out = tmp_path / "out"
        result = process_image(source, config, model, device, out)

        assert set(result.written) == {"npy", "preview", "metadata"}
        assert result.output_paths.npy.exists()
        assert result.output_paths.preview.exists()
        assert result.output_paths.metadata.exists()
        assert not result.output_paths.geotiff.exists(), (
            "a depth raster with no CRS would be misleading and must not be written"
        )

    def test_depth_array_matches_the_input_grid(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """The deliverable is full-resolution float32 on the source grid."""
        source = _write_png(tmp_path / "scene.png", height=96, width=72)
        result = process_image(source, config, model, device, tmp_path / "out")
        depth = np.load(result.output_paths.npy)
        assert depth.shape == (96, 72)
        assert depth.dtype == np.float32
        assert np.isfinite(depth).all()

    def test_preview_png_is_readable_and_rgb(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """The preview must open in any viewer a judge is likely to use."""
        source = _write_png(tmp_path / "scene.png")
        result = process_image(source, config, model, device, tmp_path / "out")
        with Image.open(result.output_paths.preview) as preview:
            assert preview.mode == "RGB"
            assert preview.size == (64, 64)

    def test_geotiff_preserves_crs_and_transform(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """Stage 2 depends on the depth raster being pixel-aligned with the source."""
        source = _write_geotiff(tmp_path / "geo.tif")
        result = process_image(source, config, model, device, tmp_path / "out")

        assert "geotiff" in result.written
        with rasterio.open(source) as original, rasterio.open(
            result.output_paths.geotiff
        ) as produced:
            assert produced.crs == original.crs
            assert produced.transform == original.transform
            assert produced.count == 1
            assert produced.dtypes[0] == "float32"
            assert produced.shape == original.shape
            assert "NOT elevation in metres" in produced.tags()["convention"]

    def test_large_image_is_tiled(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """Above the tile budget, multiple forward passes are stitched."""
        source = _write_png(tmp_path / "big.png", height=300, width=400)
        result = process_image(source, config, model, device, tmp_path / "out")
        assert result.plan is not None and result.plan.is_tiled
        assert model.calls == len(result.plan) > 1
        assert np.load(result.output_paths.npy).shape == (300, 400)

    def test_small_image_is_a_single_pass(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """Below the budget there is exactly one forward pass."""
        source = _write_png(tmp_path / "small.png", height=64, width=64)
        process_image(source, config, model, device, tmp_path / "out")
        assert model.calls == 1

    def test_tile_progress_is_reported_as_it_happens(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """Each finished tile is announced, in order, with the total.

        The web platform's progress bar rides on this. Without it a multi-tile
        run is one silent step that can hold the bar at a single value for
        several seconds, which reads as a hang.
        """
        seen: list[tuple[int, int]] = []
        source = _write_png(tmp_path / "big.png", height=300, width=400)
        result = process_image(source, config, model, device, tmp_path / "out",
                               on_tile=lambda done, total: seen.append((done, total)))
        assert result.plan is not None
        total = len(result.plan)
        assert total > 1
        assert seen == [(i + 1, total) for i in range(total)]

    def test_tile_progress_is_optional(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """The callback is additive: the CLI passes none and is unaffected."""
        source = _write_png(tmp_path / "big.png", height=300, width=400)
        result = process_image(source, config, model, device, tmp_path / "out")
        assert result.plan is not None and result.plan.is_tiled

    def test_no_overwrite_skips_completed_work(
        self, tmp_path: Path, device: DeviceInfo, model: StubDepthModel
    ) -> None:
        """Re-running a batch must not redo finished images when asked not to."""
        config = Stage1Config(max_tile_size=128, overlap=32, overwrite=False)
        source = _write_png(tmp_path / "scene.png")
        out = tmp_path / "out"
        process_image(source, config, model, device, out)
        calls_after_first = model.calls
        second = process_image(source, config, model, device, out)
        assert second.skipped
        assert model.calls == calls_after_first


class TestMetadataSidecar:
    """The reproducibility record, which is expensive to reconstruct later."""

    @pytest.fixture()
    def metadata(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> dict[str, Any]:
        """Process a tiled GeoTIFF and return the parsed sidecar."""
        source = _write_geotiff(tmp_path / "geo.tif", height=300, width=260)
        result = process_image(source, config, model, device, tmp_path / "out")
        return json.loads(result.output_paths.metadata.read_text(encoding="utf-8"))

    def test_records_everything_needed_to_reproduce_the_run(
        self, metadata: dict[str, Any]
    ) -> None:
        """Model, device, dimensions, tile count, timing and timestamp."""
        assert metadata["model"]["model_id"] == "stub/depth-model"
        assert metadata["device"]["kind"] == "cpu"
        assert metadata["device"]["name"]
        assert metadata["input"]["width"] == 260
        assert metadata["input"]["height"] == 300
        assert metadata["tiling"]["tile_count"] > 1
        assert metadata["tiling"]["is_tiled"] is True
        assert metadata["timing"]["inference_seconds"] >= 0.0
        assert metadata["timing"]["total_seconds"] >= metadata["timing"][
            "inference_seconds"
        ]
        assert len(metadata["timing"]["per_tile_seconds"]) == metadata["tiling"][
            "tile_count"
        ]
        assert metadata["created_utc"].endswith("+00:00")
        assert metadata["config"]["max_tile_size"] == 128

    def test_records_georeferencing_and_the_stage2_branch(
        self, metadata: dict[str, Any]
    ) -> None:
        """The branch decision is written down, not left to be re-derived."""
        assert metadata["input"]["is_georeferenced"] is True
        assert "32643" in metadata["input"]["crs"]
        assert len(metadata["input"]["transform"]) == 6
        assert metadata["stage2_handoff"]["branch"] == "georeferenced"

    def test_records_tile_alignment_adjustments(
        self, metadata: dict[str, Any]
    ) -> None:
        """Per-tile scale/shift is recorded so odd seams can be diagnosed later."""
        adjustments = metadata["tiling"]["tile_adjustments"]
        assert len(adjustments) == metadata["tiling"]["tile_count"]
        assert adjustments[0]["scale"] == 1.0
        assert any(entry["overlap_pixels"] > 0 for entry in adjustments[1:])

    def test_states_the_non_metric_caveat(self, metadata: dict[str, Any]) -> None:
        """No artifact may leave Stage 1 implying metric elevation."""
        caveats = " ".join(metadata["caveats"]).lower()
        assert "not elevation in metres" in caveats
        assert "not comparable across images" in caveats
        assert "unitless" in metadata["depth_convention"]

    def test_records_depth_statistics(self, metadata: dict[str, Any]) -> None:
        """Range and percentiles make a collapsed prediction visible at a glance."""
        stats = metadata["depth_statistics"]
        assert stats["valid_pixel_count"] == 300 * 260
        assert stats["non_finite_pixel_count"] == 0
        assert stats["min"] < stats["max"]
        assert set(stats["percentiles"]) == {"p1", "p5", "p25", "p50", "p75", "p95", "p99"}

    def test_sidecar_round_trips_into_the_stage2_handoff(
        self, tmp_path: Path, config: Stage1Config, device: DeviceInfo,
        model: StubDepthModel
    ) -> None:
        """Stage 2 can pick up a finished run from disk with no re-inference."""
        source = _write_geotiff(tmp_path / "geo.tif")
        result = process_image(source, config, model, device, tmp_path / "out")
        handoff = DepthMapHandoff.from_metadata(result.output_paths.metadata)
        assert handoff.is_georeferenced
        assert handoff.shape == (64, 64)
        assert handoff.relative_depth.dtype == np.float32
        assert handoff.source_image_path.name == "geo.tif"


class TestBatch:
    """Batch-mode behaviour: keep going, report clearly, summarise."""

    def test_processes_every_supported_file(
        self, tmp_path: Path, config: Stage1Config
    ) -> None:
        """A directory of mixed formats is processed in one run."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        _write_png(inputs / "a.png")
        _write_png(inputs / "b.jpg")
        _write_geotiff(inputs / "c.tif")
        summary = run_batch(inputs, tmp_path / "out", config, StubDepthModel)
        assert summary.processed_count == 3
        assert not summary.failures

    def test_one_bad_file_does_not_abort_the_batch(
        self, tmp_path: Path, config: Stage1Config
    ) -> None:
        """An unattended overnight batch must survive a single corrupt file."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        _write_png(inputs / "good1.png")
        (inputs / "bad.png").write_bytes(b"not an image at all")
        _write_png(inputs / "good2.png")

        summary = run_batch(inputs, tmp_path / "out", config, StubDepthModel)
        assert summary.processed_count == 2
        assert len(summary.failures) == 1
        assert summary.failures[0][0].name == "bad.png"

    def test_writes_a_run_summary_for_a_batch(
        self, tmp_path: Path, config: Stage1Config
    ) -> None:
        """The summary records failures alongside successes."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        _write_png(inputs / "a.png")
        (inputs / "bad.tif").write_bytes(b"II*\x00garbage")
        out = tmp_path / "out"

        run_batch(inputs, out, config, StubDepthModel)
        summary = json.loads((out / "stage1_run_summary.json").read_text())
        assert len(summary["processed"]) == 1
        assert len(summary["failures"]) == 1
        assert "bad.tif" in summary["failures"][0]["input"]

    def test_single_file_input_works(
        self, tmp_path: Path, config: Stage1Config
    ) -> None:
        """--input may be one file rather than a directory."""
        source = _write_png(tmp_path / "one.png")
        summary = run_batch(source, tmp_path / "out", config, StubDepthModel)
        assert summary.processed_count == 1

    def test_missing_input_raises_before_the_model_loads(
        self, tmp_path: Path, config: Stage1Config
    ) -> None:
        """Cheap mistakes must not cost a checkpoint download."""
        loaded: list[str] = []

        def factory(cfg: Stage1Config, dev: DeviceInfo) -> StubDepthModel:
            """Record that the model was constructed."""
            loaded.append("yes")
            return StubDepthModel(cfg, dev)

        with pytest.raises(InputError, match="does not exist"):
            run_batch(tmp_path / "absent", tmp_path / "out", config, factory)
        assert not loaded, "the model must not load before inputs are validated"


class TestCli:
    """The CLI surface: argument wiring and exit codes."""

    @pytest.fixture(autouse=True)
    def _stub_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the real checkpoint everywhere the pipeline constructs one."""
        monkeypatch.setattr(pipeline_module, "DepthAnythingV2", StubDepthModel)

    def test_successful_run_exits_zero_and_writes_outputs(
        self, tmp_path: Path
    ) -> None:
        """The documented happy path, exercised through argv."""
        source = _write_png(tmp_path / "scene.png")
        out = tmp_path / "out"
        code = run_stage1.main(
            ["--input", str(source), "--output-dir", str(out),
             "--model-size", "small", "--max-tile-size", "128", "--overlap", "32"]
        )
        assert code == run_stage1.EXIT_OK
        assert (out / "scene_depth.npy").exists()
        assert (out / "scene_stage1.json").exists()

    def test_cli_flags_override_the_config_file(self, tmp_path: Path) -> None:
        """The precedence rule, checked through the sidecar it is recorded in."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "model_size: large\nmax_tile_size: 1024\noverlap: 128\n", encoding="utf-8"
        )
        source = _write_png(tmp_path / "scene.png")
        out = tmp_path / "out"
        code = run_stage1.main(
            ["--input", str(source), "--output-dir", str(out),
             "--config", str(config_path), "--max-tile-size", "256"]
        )
        assert code == run_stage1.EXIT_OK
        metadata = json.loads((out / "scene_stage1.json").read_text())
        assert metadata["config"]["max_tile_size"] == 256, "CLI must win"
        assert metadata["config"]["model_size"] == "large", "file value must survive"
        assert metadata["config"]["overlap"] == 128

    def test_failed_file_gives_a_non_zero_exit_code(self, tmp_path: Path) -> None:
        """A partial failure must be detectable by a script or CI step."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        _write_png(inputs / "good.png")
        (inputs / "bad.png").write_bytes(b"junk")
        code = run_stage1.main(
            ["--input", str(inputs), "--output-dir", str(tmp_path / "out"),
             "--max-tile-size", "128", "--overlap", "32"]
        )
        assert code == run_stage1.EXIT_PARTIAL_FAILURE

    def test_bad_config_exits_with_the_startup_code(self, tmp_path: Path) -> None:
        """A config error is distinguishable from a per-image failure."""
        code = run_stage1.main(
            ["--input", str(tmp_path), "--output-dir", str(tmp_path / "out"),
             "--config", str(tmp_path / "missing.yaml")]
        )
        assert code == run_stage1.EXIT_STARTUP_FAILURE

    def test_missing_input_exits_with_the_startup_code(self, tmp_path: Path) -> None:
        """A wrong --input path is a startup failure, not a partial one."""
        code = run_stage1.main(
            ["--input", str(tmp_path / "absent"), "--output-dir", str(tmp_path / "out")]
        )
        assert code == run_stage1.EXIT_STARTUP_FAILURE

    def test_per_file_progress_is_logged_to_stdout(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Progress must be visible while a batch runs, not only at the end."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        _write_png(inputs / "a.png")
        _write_png(inputs / "b.png")
        run_stage1.main(
            ["--input", str(inputs), "--output-dir", str(tmp_path / "out"),
             "--max-tile-size", "128", "--overlap", "32"]
        )
        stdout = capsys.readouterr().out
        assert "[1/2]" in stdout and "[2/2]" in stdout
        assert "Device:" in stdout
        assert "done in" in stdout

    def test_unreadable_image_is_logged_without_a_traceback(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A bad file produces a sentence, not a stack trace to decode."""
        inputs = tmp_path / "in"
        inputs.mkdir()
        (inputs / "bad.png").write_bytes(b"junk")
        run_stage1.main(
            ["--input", str(inputs), "--output-dir", str(tmp_path / "out")]
        )
        captured = capsys.readouterr()
        assert "Traceback" not in captured.out + captured.err
        assert "bad.png failed" in captured.out


def test_unreadable_image_error_carries_a_remedy() -> None:
    """Every user-facing error should say what to do next, not just what broke."""
    error = UnreadableImageError("broken", "try this")
    assert "-> try this" in str(error)
