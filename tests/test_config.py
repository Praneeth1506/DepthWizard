"""Unit tests for config resolution and validation.

Covers the precedence rule the CLI depends on (defaults < YAML file < flags)
and the validation that turns a bad setting into a clear message instead of a
confusing failure deep in the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stage1_depth.config import MODEL_IDS, Stage1Config, load_config
from stage1_depth.errors import ConfigError


def _write_yaml(tmp_path: Path, text: str) -> Path:
    """Write a YAML config file into a temp dir and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestDefaults:
    """The built-in defaults are themselves part of the specification."""

    def test_defaults_match_the_project_specification(self) -> None:
        """Large checkpoint, 1024 px tiles, 128 px overlap, per CLAUDE.md."""
        config = Stage1Config()
        assert config.model_size == "large"
        assert config.max_tile_size == 1024
        assert config.overlap == 128
        assert config.device == "auto"
        assert config.resolved_model_id == MODEL_IDS["large"]

    def test_stride_is_tile_minus_overlap(self) -> None:
        """Stride is derived, never configured independently."""
        assert Stage1Config(max_tile_size=512, overlap=64).stride == 448

    def test_explicit_model_id_wins_over_size(self) -> None:
        """A pinned repo id or local snapshot overrides the size shorthand."""
        config = Stage1Config(model_size="small", model_id="org/custom-depth")
        assert config.resolved_model_id == "org/custom-depth"

    def test_config_is_json_serialisable(self) -> None:
        """to_dict() feeds the metadata sidecar, so it must hold no tuples."""
        payload = Stage1Config().to_dict()
        assert isinstance(payload["stretch_percentiles"], list)
        assert isinstance(payload["extensions"], list)
        assert payload["resolved_model_id"].endswith("Large-hf")


class TestValidation:
    """Invalid settings must fail at construction with an explanation."""

    def test_unknown_model_size_is_rejected(self) -> None:
        """A typo in the checkpoint size lists the valid choices."""
        with pytest.raises(ConfigError, match="Unknown model_size"):
            Stage1Config(model_size="enormous")  # type: ignore[arg-type]

    def test_overlap_must_be_smaller_than_the_tile(self) -> None:
        """Otherwise tiles never advance and planning would not terminate."""
        with pytest.raises(ConfigError, match="must be smaller than max_tile_size"):
            Stage1Config(max_tile_size=256, overlap=256)

    def test_negative_overlap_is_rejected(self) -> None:
        """Negative overlap would leave uncovered gaps between tiles."""
        with pytest.raises(ConfigError, match="overlap must be"):
            Stage1Config(overlap=-1)

    def test_tiny_tiles_are_rejected(self) -> None:
        """Below 64 px a tile carries almost no structure for the model."""
        with pytest.raises(ConfigError, match="at least 64"):
            Stage1Config(max_tile_size=32)

    def test_unknown_device_is_rejected(self) -> None:
        """Caught at config time rather than after the checkpoint downloads."""
        with pytest.raises(ConfigError, match="Unknown device"):
            Stage1Config(device="tpu")

    @pytest.mark.parametrize("percentiles", [(98.0, 2.0), (-1.0, 50.0), (0.0, 101.0)])
    def test_bad_stretch_percentiles_are_rejected(
        self, percentiles: tuple[float, float]
    ) -> None:
        """The clip range must be ordered and inside [0, 100]."""
        with pytest.raises(ConfigError, match="stretch_percentiles"):
            Stage1Config(stretch_percentiles=percentiles)

    def test_bad_memory_fraction_is_rejected(self) -> None:
        """A fraction outside (0, 1] would disable or invert the memory guard."""
        with pytest.raises(ConfigError, match="memory_safety_fraction"):
            Stage1Config(memory_safety_fraction=1.5)


class TestPrecedence:
    """Defaults < config file < CLI overrides."""

    def test_yaml_overrides_defaults(self, tmp_path: Path) -> None:
        """Keys present in the file replace the built-in defaults."""
        path = _write_yaml(tmp_path, "model_size: small\nmax_tile_size: 512\n")
        config = load_config(path)
        assert config.model_size == "small"
        assert config.max_tile_size == 512
        assert config.overlap == 128  # untouched key keeps its default

    def test_cli_overrides_yaml(self, tmp_path: Path) -> None:
        """An explicit flag beats the same key in the config file."""
        path = _write_yaml(tmp_path, "model_size: small\noverlap: 64\n")
        config = load_config(path, {"model_size": "base", "overlap": None})
        assert config.model_size == "base"
        assert config.overlap == 64, "a None override must not clobber the file"

    def test_none_overrides_are_ignored(self, tmp_path: Path) -> None:
        """'Flag not given' is passed as None and must change nothing.

        This is the mechanism that lets the CLI pass every flag on every run.
        """
        path = _write_yaml(tmp_path, "colormap: turbo\n")
        config = load_config(path, {key: None for key in ("colormap", "model_size")})
        assert config.colormap == "turbo"

    def test_overrides_work_with_no_config_file(self) -> None:
        """--config is optional; overrides still apply to the defaults."""
        config = load_config(None, {"max_tile_size": 768})
        assert config.max_tile_size == 768

    def test_shipped_default_config_loads(self) -> None:
        """configs/default.yaml must stay in sync with the dataclass fields."""
        repo_root = Path(__file__).resolve().parents[1]
        config = load_config(repo_root / "configs" / "default.yaml")
        assert config.model_size == "large"
        assert config.max_tile_size == 1024
        assert config.overlap == 128


class TestConfigFileErrors:
    """Config file problems must be reported precisely."""

    def test_missing_file_is_reported(self, tmp_path: Path) -> None:
        """A wrong --config path is a startup error, not a silent default."""
        with pytest.raises(ConfigError, match="Config file not found"):
            load_config(tmp_path / "nope.yaml")

    def test_unknown_key_is_rejected(self, tmp_path: Path) -> None:
        """A typo'd key must not be silently ignored."""
        path = _write_yaml(tmp_path, "max_tile_sizee: 512\n")
        with pytest.raises(ConfigError, match="Unknown config key"):
            load_config(path)

    def test_malformed_yaml_is_reported(self, tmp_path: Path) -> None:
        """Broken YAML names the file rather than raising from deep in pyyaml."""
        path = _write_yaml(tmp_path, "model_size: [unclosed\n")
        with pytest.raises(ConfigError, match="not valid YAML"):
            load_config(path)

    def test_non_mapping_yaml_is_rejected(self, tmp_path: Path) -> None:
        """A YAML list is valid YAML but not a config."""
        path = _write_yaml(tmp_path, "- one\n- two\n")
        with pytest.raises(ConfigError, match="top-level mapping"):
            load_config(path)

    def test_empty_file_is_treated_as_all_defaults(self, tmp_path: Path) -> None:
        """An empty config file is legal and means 'use the defaults'."""
        assert load_config(_write_yaml(tmp_path, "")).model_size == "large"

    def test_string_values_are_coerced(self, tmp_path: Path) -> None:
        """Quoted numbers and booleans are a common YAML slip; accept them."""
        path = _write_yaml(tmp_path, 'max_tile_size: "512"\nalign_tiles: "false"\n')
        config = load_config(path)
        assert config.max_tile_size == 512
        assert config.align_tiles is False

    def test_uncoercible_value_is_reported(self, tmp_path: Path) -> None:
        """A non-numeric tile size names the offending key."""
        path = _write_yaml(tmp_path, "max_tile_size: wide\n")
        with pytest.raises(ConfigError, match="max_tile_size"):
            load_config(path)
