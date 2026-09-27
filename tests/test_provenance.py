"""Tests for run provenance and for CLI/YAML configuration parity.

Two things are checked here that are easy to regress silently:

* the sidecar records *three separate identities* (code, weights, environment)
  under names that cannot be confused with each other;
* every runtime-affecting config field is reachable from both the YAML file and
  the CLI, in both directions for booleans.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

from stage1_depth.config import Stage1Config, load_config
from stage1_depth.provenance import (
    REPO_ROOT,
    environment_provenance,
    git_provenance,
)

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import run_stage1  # noqa: E402  (needs the path entry above)

_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class TestGitProvenance:
    """This project's own commit, recorded so a run traces back to its code."""

    def test_reports_this_repository_not_the_working_directory(self) -> None:
        """The commit must come from where the code lives, not where it ran.

        A judge running the CLI from another directory must still get the
        commit of the checkout that produced the output.
        """
        assert (REPO_ROOT / "src" / "stage1_depth").is_dir()
        assert REPO_ROOT == REPO

    def test_reports_a_commit_and_a_status(self) -> None:
        """Either a real SHA, or None with a reason — never a bare blank."""
        info = git_provenance()
        assert info["status"] in {"ok", "not_a_git_repository", "git_unavailable"}
        if info["status"] == "ok":
            assert _SHA_PATTERN.match(info["git_commit"])
            assert info["git_commit_short"] == info["git_commit"][:12]
            assert isinstance(info["git_is_dirty"], bool)
        else:
            assert info["git_commit"] is None

    def test_never_raises(self) -> None:
        """Provenance capture must never be able to fail a run."""
        assert isinstance(git_provenance(), dict)


class TestEnvironmentProvenance:
    """Installed library versions, including the ones torch drags in."""

    @pytest.mark.parametrize(
        "key",
        ["torch_version", "torchvision_version", "transformers_version",
         "numpy_version", "rasterio_version", "pillow_version"],
    )
    def test_records_tracked_package_versions(self, key: str) -> None:
        """Record every tracked version, torchvision included, not just torch.

        The transformers 5.x image processor for Depth Anything runs on
        torchvision, so its version affects the pixels the model sees and
        belongs in the reproducibility record.
        """
        assert environment_provenance()[key]

    def test_records_the_interpreter_and_platform(self) -> None:
        """Python and OS identify the wheel set that was actually used."""
        info = environment_provenance()
        assert info["python_version"].count(".") == 2
        assert info["platform"]
        assert info["machine"]

    def test_absent_package_is_none_not_missing(self) -> None:
        """A key that is present-but-None is unambiguous; an absent key is not."""
        from stage1_depth import provenance

        original = provenance._TRACKED_PACKAGES
        provenance._TRACKED_PACKAGES = (*original, "definitely-not-installed-xyz")
        try:
            info = provenance.environment_provenance()
        finally:
            provenance._TRACKED_PACKAGES = original
        assert "definitely-not-installed-xyz_version" in info
        assert info["definitely-not-installed-xyz_version"] is None


class TestSidecarProvenanceBlocks:
    """The three identities must be separable in a real sidecar."""

    @pytest.fixture()
    def sidecar(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
        """Run the CLI against a stand-in model and return the parsed sidecar."""
        import numpy as np
        from PIL import Image

        from stage1_depth import pipeline as pipeline_module
        from tests.test_pipeline import StubDepthModel

        monkeypatch.setattr(pipeline_module, "DepthAnythingV2", StubDepthModel)
        rng = np.random.default_rng(5)
        source = tmp_path / "scene.png"
        Image.fromarray(
            rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), mode="RGB"
        ).save(source)
        out = tmp_path / "out"
        assert run_stage1.main(
            ["--input", str(source), "--output-dir", str(out)]
        ) == run_stage1.EXIT_OK
        return json.loads((out / "scene_stage1.json").read_text(encoding="utf-8"))

    def test_code_weights_and_environment_are_separate_blocks(
        self, sidecar: dict
    ) -> None:
        """Each identity has its own block, so neither can be mistaken for the other."""
        assert {"code", "model", "environment"} <= set(sidecar)
        assert "git_commit" in sidecar["code"]
        assert "huggingface_revision_sha" in sidecar["model"]
        assert "torchvision_version" in sidecar["environment"]

    def test_no_ambiguously_named_hash_remains(self, sidecar: dict) -> None:
        """A bare 'commit hash' key would be exactly the ambiguity to avoid."""
        assert "revision_commit_hash" not in sidecar["model"]
        assert "commit_hash" not in sidecar["model"]
        for key in sidecar["model"]:
            if "commit" in key or "revision" in key:
                assert key.startswith("huggingface_"), (
                    f"model.{key} does not say whose revision it is"
                )

    def test_schema_version_was_bumped(self, sidecar: dict) -> None:
        """Consumers can tell pre- and post-provenance sidecars apart."""
        assert sidecar["schema_version"] == "1.1"


class TestConfigParity:
    """Every config field must be reachable from both layers."""

    def test_every_field_has_a_cli_override(self) -> None:
        """No field may be YAML-only; the CLI must be able to override it all."""
        source = (REPO / "run_stage1.py").read_text(encoding="utf-8")
        wired = set(re.findall(r'"(\w+)": args\.', source))
        fields = {f.name for f in dataclasses.fields(Stage1Config)}
        assert fields - wired == set(), f"no CLI override for: {sorted(fields - wired)}"

    def test_every_field_appears_in_the_shipped_yaml(self) -> None:
        """A field absent from the documented config file is undiscoverable."""
        text = (REPO / "configs" / "default.yaml").read_text(encoding="utf-8")
        documented = set(yaml.safe_load(text) or {}) | set(
            re.findall(r"^#\s*(\w+):", text, re.M)
        )
        fields = {f.name for f in dataclasses.fields(Stage1Config)}
        assert fields - documented == set(), (
            f"not in configs/default.yaml: {sorted(fields - documented)}"
        )

    @pytest.mark.parametrize(
        ("field", "flag_on", "flag_off"),
        [
            ("align_tiles", "--align-tiles", "--no-align-tiles"),
            ("overwrite", "--overwrite", "--no-overwrite"),
            ("recursive", "--recursive", "--no-recursive"),
            ("half_precision", "--half-precision", "--no-half-precision"),
            ("allow_mps", "--allow-mps", "--no-allow-mps"),
            ("save_npy", "--save-npy", "--no-save-npy"),
            ("save_colormap", "--save-preview", "--no-save-preview"),
            ("save_geotiff", "--save-geotiff", "--no-save-geotiff"),
            ("save_metadata", "--save-metadata", "--no-save-metadata"),
        ],
    )
    def test_boolean_flags_override_yaml_in_both_directions(
        self, tmp_path: Path, field: str, flag_on: str, flag_off: str
    ) -> None:
        """A one-way flag cannot override a YAML value set the other way.

        Before this was fixed, ``align_tiles: false`` in a config file could
        not be re-enabled from the command line at all.
        """
        parser = run_stage1.build_parser()
        base = ["--input", "x", "--output-dir", "y"]

        turned_on = getattr(parser.parse_args([*base, flag_on]), field)
        turned_off = getattr(parser.parse_args([*base, flag_off]), field)
        unspecified = getattr(parser.parse_args(base), field)

        assert turned_on is True
        assert turned_off is False
        assert unspecified is None, "an untyped flag must not override the YAML"

        config_path = tmp_path / "c.yaml"
        config_path.write_text(f"{field}: false\n", encoding="utf-8")
        assert getattr(load_config(config_path, {field: True}), field) is True
        assert getattr(load_config(config_path, {field: None}), field) is False

    def test_value_flags_override_yaml(self, tmp_path: Path) -> None:
        """The non-boolean additions follow the same precedence rule."""
        config_path = tmp_path / "c.yaml"
        config_path.write_text(
            "feather: cosine\nmemory_safety_fraction: 0.6\n"
            "stretch_percentiles: [2.0, 98.0]\n",
            encoding="utf-8",
        )
        parser = run_stage1.build_parser()
        args = parser.parse_args([
            "--input", "x", "--output-dir", "y",
            "--feather", "linear",
            "--memory-safety-fraction", "0.25",
            "--stretch-percentiles", "5", "95",
            "--model-id", "org/fork",
            "--extensions", "tif", ".PNG",
        ])
        config = load_config(config_path, {
            "feather": args.feather,
            "memory_safety_fraction": args.memory_safety_fraction,
            "stretch_percentiles": args.stretch_percentiles,
            "model_id": args.model_id,
            "extensions": args.extensions,
        })
        assert config.feather == "linear"
        assert config.memory_safety_fraction == 0.25
        assert config.stretch_percentiles == (5.0, 95.0)
        assert config.resolved_model_id == "org/fork"
        assert config.extensions == (".tif", ".png"), (
            "extensions must be normalised: a dotless entry would match nothing"
        )


class TestSidecarRecordsRunConfig:
    """The sidecar must pin every parameter that moved the output values.

    Stage 2 will fit against these depth maps. If a run's effective tile size,
    blending mode or resampling is not written down, two runs that disagree
    cannot be told apart after the fact — which is the expensive kind of
    ambiguity, because it surfaces only once the numbers are already published.
    """

    #: Config fields that change the pixel values Stage 1 writes. Kept explicit
    #: rather than derived, so that adding an output-affecting field without
    #: considering the sidecar fails this test.
    OUTPUT_AFFECTING = (
        "model_size",
        "model_id",
        "max_tile_size",
        "overlap",
        "align_tiles",
        "feather",
        "colormap",
        "stretch_percentiles",
        "half_precision",
        "device",
    )

    @pytest.fixture()
    def tiled_sidecar(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
        """Run a tiled image through the CLI with non-default settings.

        Non-default values on purpose: a sidecar that happens to contain the
        defaults proves nothing about whether the *resolved* values were
        recorded.
        """
        import numpy as np
        from PIL import Image

        from stage1_depth import pipeline as pipeline_module
        from tests.test_pipeline import StubDepthModel

        monkeypatch.setattr(pipeline_module, "DepthAnythingV2", StubDepthModel)
        rng = np.random.default_rng(9)
        source = tmp_path / "scene.png"
        Image.fromarray(
            rng.integers(0, 256, (600, 700, 3), dtype=np.uint8), mode="RGB"
        ).save(source)

        config_path = tmp_path / "c.yaml"
        config_path.write_text("max_tile_size: 1024\nfeather: cosine\n", encoding="utf-8")

        out = tmp_path / "out"
        assert run_stage1.main([
            "--input", str(source), "--output-dir", str(out),
            "--config", str(config_path),
            "--max-tile-size", "256", "--overlap", "64", "--align-tiles",
            "--feather", "linear", "--colormap", "turbo",
            "--stretch-percentiles", "5", "95",
        ]) == run_stage1.EXIT_OK
        return json.loads((out / "scene_stage1.json").read_text(encoding="utf-8"))

    @pytest.mark.parametrize("field", OUTPUT_AFFECTING)
    def test_every_output_affecting_field_is_recorded(
        self, tiled_sidecar: dict, field: str
    ) -> None:
        """Each output-affecting config field appears in the sidecar."""
        assert field in tiled_sidecar["config"], f"config.{field} missing from sidecar"

    def test_records_resolved_values_not_file_defaults(
        self, tiled_sidecar: dict
    ) -> None:
        """The values recorded are the ones used, after CLI beat the YAML."""
        config = tiled_sidecar["config"]
        assert config["max_tile_size"] == 256, "CLI override was not the value recorded"
        assert config["overlap"] == 64
        assert config["feather"] == "linear"
        assert config["colormap"] == "turbo"
        assert config["stretch_percentiles"] == [5.0, 95.0]

    def test_every_config_field_reaches_the_sidecar(
        self, tiled_sidecar: dict
    ) -> None:
        """No config field may be silently dropped on the way to the sidecar."""
        fields = {f.name for f in dataclasses.fields(Stage1Config)}
        missing = fields - set(tiled_sidecar["config"])
        assert not missing, f"config fields missing from sidecar: {sorted(missing)}"

    def test_records_the_fixed_resample_mode(self, tiled_sidecar: dict) -> None:
        """Resampling is hardcoded, which is a reason to record it, not to omit it."""
        resample = tiled_sidecar["model"]["tile_resample"]
        assert resample["mode"] == "bicubic"
        assert resample["align_corners"] is False

    def test_records_the_effective_device_and_precision(
        self, tiled_sidecar: dict
    ) -> None:
        """What was requested and what actually ran are both recorded.

        ``config.half_precision`` is the request; ``device.half_precision`` is
        what took effect, and they differ whenever float16 is asked for off
        CUDA. Recording only one of them would misreport the run.
        """
        assert tiled_sidecar["device"]["kind"] in {"cuda", "mps", "cpu"}
        assert "half_precision" in tiled_sidecar["device"]
        assert "half_precision" in tiled_sidecar["config"]

    def test_records_per_tile_scale_and_shift(self, tiled_sidecar: dict) -> None:
        """Alignment moves values, so its per-tile parameters must be recorded."""
        tiling = tiled_sidecar["tiling"]
        assert tiling["is_tiled"] is True
        adjustments = tiling["tile_adjustments"]
        assert len(adjustments) == tiling["tile_count"] > 1
        for entry in adjustments:
            assert {"tile_index", "scale", "shift", "overlap_pixels",
                    "overlap_pairs"} <= set(entry)
        # Alignment solves one additive offset per tile and no scale at all,
        # so scale is a fixed 1.0 and `shift` is the value that must be real.
        assert all(entry["scale"] == 1.0 for entry in adjustments)
        assert any(entry["shift"] != 0.0 for entry in adjustments), (
            "alignment ran but every tile recorded shift 0.0, which would mean "
            "the recorded values are placeholders rather than the solved ones"
        )
        assert sum(entry["shift"] for entry in adjustments) == pytest.approx(
            0.0, abs=1e-6
        ), "the offsets must sum to zero, or alignment moved the whole scene"
