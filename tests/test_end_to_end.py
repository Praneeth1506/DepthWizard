"""End-to-end smoke test against the real Depth Anything V2 checkpoint.

Marked ``slow`` because the first run downloads a checkpoint (~100 MB for
Small) and inference on CPU takes seconds per tile. The fast suite must stay
runnable without it::

    pytest -m "not slow"          # fast: tiling, config, I/O, pipeline
    pytest -m slow                # this file only
    pytest                        # everything

It uses the **Small** checkpoint regardless of the configured default: this test
answers "does the real model wire up correctly", which Small settles just as
well as Large at a fraction of the download and runtime. Accuracy is Stage 2's
question and is measured against LiDAR, not asserted here.

If ``sample_data/`` contains imagery, the first file is used; otherwise a
synthetic scene is generated, so the test works in a fresh clone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stage1_depth.config import Stage1Config
from stage1_depth.device import select_device
from stage1_depth.io_utils import discover_inputs
from stage1_depth.pipeline import process_image

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO_ROOT / "sample_data"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import run_stage1  # noqa: E402  (needs the path entry above)

pytestmark = pytest.mark.slow


def _synthetic_scene(path: Path, height: int = 384, width: int = 512) -> Path:
    """Write a synthetic overhead-looking scene with clear structure.

    Blocks on a textured ground plane give the depth model something with real
    edges to respond to, so a flat or collapsed prediction is detectable.

    Args:
        path: Destination PNG path.
        height: Image height.
        width: Image width.

    Returns:
        The path written.
    """
    rng = np.random.default_rng(2026)
    ground = rng.integers(70, 110, (height, width, 3), dtype=np.uint8)
    for row0, col0, size, value in (
        (60, 80, 90, 210), (200, 260, 120, 180), (110, 330, 70, 235),
    ):
        ground[row0:row0 + size, col0:col0 + size] = value
        ground[row0 + size:row0 + size + 12, col0 + 12:col0 + size + 12] = 45  # shadow
    Image.fromarray(ground, mode="RGB").save(path)
    return path


@pytest.fixture(scope="module")
def input_image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a real sample image if one exists, else a synthetic one."""
    if SAMPLE_DATA.is_dir():
        try:
            found = discover_inputs(SAMPLE_DATA, Stage1Config().extensions)
        except Exception:  # noqa: BLE001 - an empty sample_data/ is the normal case
            found = []
        if found:
            return found[0]
    return _synthetic_scene(tmp_path_factory.mktemp("sample") / "synthetic_scene.png")


@pytest.fixture(scope="module")
def smoke_config() -> Stage1Config:
    """Small checkpoint, forced tiling, so one run covers both code paths."""
    return Stage1Config(model_size="small", max_tile_size=256, overlap=64)


def test_real_model_produces_a_usable_depth_map(
    tmp_path: Path, input_image: Path, smoke_config: Stage1Config
) -> None:
    """The full path: real checkpoint, real tiling, real artifacts on disk."""
    from stage1_depth.depth_model import DepthAnythingV2

    device = select_device(smoke_config.device, smoke_config.allow_mps)
    model = DepthAnythingV2(smoke_config, device)
    result = process_image(input_image, smoke_config, model, device, tmp_path)

    depth = np.load(result.output_paths.npy)
    with Image.open(input_image) as source:
        expected_shape = (source.height, source.width)

    assert depth.shape == expected_shape, "depth must be on the source pixel grid"
    assert depth.dtype == np.float32
    assert np.isfinite(depth).all(), "the model must not emit NaNs or infinities"
    assert depth.std() > 1e-3, (
        "a near-constant depth map means the model or the preprocessing is "
        "broken, not that the terrain is flat"
    )
    assert result.output_paths.preview.exists()
    assert result.inference_seconds > 0.0


def test_real_model_records_its_own_provenance(
    tmp_path: Path, input_image: Path, smoke_config: Stage1Config
) -> None:
    """The sidecar must identify the actual checkpoint, not just 'small'."""
    from stage1_depth.depth_model import DepthAnythingV2

    device = select_device(smoke_config.device, smoke_config.allow_mps)
    model = DepthAnythingV2(smoke_config, device)
    result = process_image(input_image, smoke_config, model, device, tmp_path)
    metadata = json.loads(result.output_paths.metadata.read_text(encoding="utf-8"))

    assert metadata["model"]["model_id"] == "depth-anything/Depth-Anything-V2-Small-hf"
    assert metadata["model"]["huggingface_repo"] == metadata["model"]["model_id"]
    assert metadata["model"]["parameter_count"] > 1_000_000

    # The weights identity: a 40-character HF revision SHA, distinct from this
    # project's own git commit. May be None when transformers resolves from a
    # local directory with no recorded revision, so the key must always exist.
    assert "huggingface_revision_sha" in metadata["model"]
    revision = metadata["model"]["huggingface_revision_sha"]
    if revision is not None:
        assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        assert revision != metadata["code"]["git_commit"], (
            "the model revision and the project commit must never be the same "
            "value; if they are, one of them is being recorded wrongly"
        )

    assert metadata["environment"]["torch_version"]
    assert metadata["environment"]["transformers_version"]
    assert metadata["environment"]["torchvision_version"]
    assert metadata["device"]["kind"] in {"cuda", "mps", "cpu"}


def test_tiled_run_leaves_no_detectable_seams(tmp_path: Path, input_image: Path) -> None:
    """Real per-tile predictions must blend into a map with no seam artifacts.

    This is the property the stitcher is responsible for, and the one that
    shows up in Stage 3: a seam is a straight ridge across the rendered mesh.
    It is checked by comparing the mean absolute horizontal gradient at the
    columns where tiles meet against the distribution over all columns — if
    blending left a step, seam columns would stand out as gradient outliers.

    Note what this deliberately does *not* assert: that a tiled run reproduces
    a whole-image run. It does not, and that is the model's behaviour rather
    than a stitching defect — monocular depth is context-dependent, so a crop
    gets a different (internally consistent) answer than the full scene. See
    the tiling caveat in README.md; it is a Stage 2 accuracy consideration, not
    a Stage 1 bug.
    """
    from stage1_depth.depth_model import DepthAnythingV2

    config = Stage1Config(model_size="small", max_tile_size=256, overlap=64)
    device = select_device("auto")
    model = DepthAnythingV2(config, device)
    result = process_image(input_image, config, model, device, tmp_path)

    assert result.plan is not None and result.plan.is_tiled
    depth = np.load(result.output_paths.npy)
    standardised = (depth - depth.mean()) / depth.std()

    column_gradient = np.abs(np.diff(standardised, axis=1)).mean(axis=0)
    seam_columns = sorted(
        {tile.col0 for tile in result.plan if tile.col0 > 0}
        | {tile.col1 - 1 for tile in result.plan if tile.col1 < result.plan.image_width}
    )
    assert seam_columns, "a tiled plan must have interior seams to check"

    seam_max = float(column_gradient[seam_columns].max())
    overall_p99 = float(np.percentile(column_gradient, 99))
    assert seam_max <= overall_p99, (
        f"tile seams stand out as gradient outliers (seam max {seam_max:.4f} > "
        f"99th percentile {overall_p99:.4f}); suspect the feathered blend"
    )


def test_cli_runs_end_to_end_with_the_real_model(
    tmp_path: Path, input_image: Path
) -> None:
    """The exact command a teammate or judge will type, start to finish."""
    output_dir = tmp_path / "outputs"
    code = run_stage1.main(
        [
            "--input", str(input_image),
            "--output-dir", str(output_dir),
            "--config", str(REPO_ROOT / "configs" / "default.yaml"),
            "--model-size", "small",
            "--max-tile-size", "256",
            "--overlap", "64",
        ]
    )
    assert code == run_stage1.EXIT_OK
    stem = input_image.stem
    assert (output_dir / f"{stem}_depth.npy").exists()
    assert (output_dir / f"{stem}_depth_preview.png").exists()
    assert (output_dir / f"{stem}_stage1.json").exists()


def test_large_checkpoint_on_a_real_gamus_tile(tmp_path: Path) -> None:
    """Exercise the submission-target Large checkpoint on a real 1024x1024 tile.

    Large is the documented default and what the submission will be judged on,
    at ~13x the parameters of Small. Everything else in this suite uses Small
    for speed, so without this test the configuration that actually ships is
    never run.

    It also pins the single-tile path: GAMUS tiles are exactly 1024x1024 and
    the default ``max_tile_size`` is 1024, so tiling must *not* fire. That
    boundary is easy to break with an off-by-one (``>`` versus ``>=``), and if
    it broke, the tiled path would silently engage on every validation tile and
    change the numbers Stage 2 is fitted against.

    Skipped when ``sample_data/`` holds no real imagery, since a synthetic
    stand-in would not test the thing this is for.
    """
    from stage1_depth.depth_model import DepthAnythingV2

    try:
        tiles = discover_inputs(SAMPLE_DATA, (".png", ".jpg", ".jpeg", ".tif"))
    except Exception:  # noqa: BLE001 - an empty sample_data/ is a valid state
        tiles = []
    if not tiles:
        pytest.skip("no real imagery in sample_data/; add tiles to run this")

    source = tiles[0]
    with Image.open(source) as handle:
        height, width = handle.height, handle.width

    config = Stage1Config(model_size="large")  # defaults: 1024 px tiles, 128 overlap
    device = select_device("auto")
    model = DepthAnythingV2(config, device)

    assert model.parameter_count > 300_000_000, "this is not the Large checkpoint"

    result = process_image(source, config, model, device, tmp_path)

    assert result.plan is not None
    if max(height, width) <= config.max_tile_size:
        assert not result.plan.is_tiled, (
            f"a {width}x{height} image must be a single pass at "
            f"max_tile_size={config.max_tile_size}, but the plan has "
            f"{len(result.plan)} tiles"
        )
        assert len(result.plan) == 1
        assert result.metadata["tiling"]["tile_count"] == 1

    depth = np.load(result.output_paths.npy)
    assert depth.shape == (height, width)
    assert depth.dtype == np.float32
    assert np.isfinite(depth).all(), "Large must not emit NaNs or infinities on MPS/CPU"
    assert depth.std() > 1e-3, "a near-constant depth map means something is broken"

    provenance = result.metadata["model"]
    assert provenance["model_id"].endswith("Large-hf")
    assert provenance["model_size"] == "large"
