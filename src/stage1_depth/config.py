"""Configuration for Stage 1.

Precedence, lowest to highest:

1. The dataclass defaults in :class:`Stage1Config`.
2. A YAML config file (``--config``).
3. Explicit CLI flags.

Nothing that a user might reasonably want to change — checkpoint size, tile
size, overlap, device, colormap — is a module-level constant. The defaults
live here in one place and every one of them is overridable from both layers
above.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import yaml

from .errors import ConfigError

__all__ = ["Stage1Config", "ModelSize", "MODEL_IDS", "load_config"]

ModelSize = Literal["small", "base", "large"]

#: Hugging Face repository ids for the three released Depth Anything V2
#: checkpoints. The "Giant" variant was announced but never published, so it is
#: deliberately absent — see docs/PROJECT_CONTEXT.md section 4.
MODEL_IDS: Final[dict[str, str]] = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}

#: File extensions the batch walker treats as candidate inputs.
DEFAULT_EXTENSIONS: Final[tuple[str, ...]] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
)


@dataclass(frozen=True)
class Stage1Config:
    """Resolved, validated settings for a Stage 1 run.

    Attributes:
        model_size: Which Depth Anything V2 checkpoint to use. ``"large"`` is
            the submission default; ``"small"`` exists for fast local
            iteration.
        model_id: Explicit Hugging Face repo id. When ``None`` it is derived
            from :attr:`model_size` via :data:`MODEL_IDS`. Set it only to pin a
            fork or a local snapshot directory.
        max_tile_size: Images larger than this in either dimension are tiled.
            Also the edge length of each square tile.
        overlap: Width in pixels of the overlap band shared by neighbouring
            tiles, and therefore the width of the feathered blend region.
        device: ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
        allow_mps: Whether ``"auto"`` may select Apple Metal. Disable to force
            CPU on macOS when comparing against a CUDA reference run.
        half_precision: Run inference in float16. Honoured on CUDA only;
            ignored with a warning elsewhere.
        align_tiles: Solve one additive value-frame offset per tile, globally
            across all overlaps, before blending. On by default since
            2026-09-25, having beaten no alignment on every test scene. The
            scale-fitting version this replaced was measurably worse than no
            alignment at all; see ``docs/PROJECT_CONTEXT.md`` §4.7 and
            :mod:`stage1_depth.tiling`.
        feather: Shape of the blend ramp across the overlap — ``"cosine"``
            (smooth, C1-continuous) or ``"linear"``.
        colormap: Colormap for the preview PNG, ``"viridis"`` or ``"turbo"``.
        stretch_percentiles: Percentile clip used to bring non-8-bit rasters
            (e.g. 16-bit satellite GeoTIFFs) into the 0-255 range the model's
            preprocessor expects.
        memory_safety_fraction: Largest share of detected available RAM a
            single image's working set may claim before Stage 1 refuses to
            start on it.
        save_npy: Write the full-precision ``.npy`` depth array.
        save_colormap: Write the colorized preview PNG.
        save_geotiff: Write a GeoTIFF (only possible for georeferenced input).
        save_metadata: Write the JSON metadata sidecar.
        overwrite: Re-process inputs whose outputs already exist.
        recursive: Recurse into subdirectories in batch mode.
        extensions: Candidate input extensions for batch mode.
        log_level: Logging verbosity for the run.
    """

    model_size: ModelSize = "large"
    model_id: str | None = None
    max_tile_size: int = 1024
    overlap: int = 128
    device: str = "auto"
    allow_mps: bool = True
    half_precision: bool = False
    align_tiles: bool = True
    feather: Literal["cosine", "linear"] = "cosine"
    colormap: Literal["viridis", "turbo"] = "viridis"
    stretch_percentiles: tuple[float, float] = (2.0, 98.0)
    memory_safety_fraction: float = 0.6
    save_npy: bool = True
    save_colormap: bool = True
    save_geotiff: bool = True
    save_metadata: bool = True
    overwrite: bool = True
    recursive: bool = False
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Validate every field, raising :class:`ConfigError` on bad values."""
        if self.model_size not in MODEL_IDS:
            raise ConfigError(
                f"Unknown model_size {self.model_size!r}.",
                f"Choose one of: {', '.join(sorted(MODEL_IDS))}.",
            )
        if self.max_tile_size < 64:
            raise ConfigError(
                f"max_tile_size must be at least 64 px (got {self.max_tile_size}).",
                "Depth Anything V2 downsamples by 14x internally; tiles below "
                "64 px carry almost no structure.",
            )
        if self.overlap < 0:
            raise ConfigError(f"overlap must be >= 0 (got {self.overlap}).")
        if self.overlap >= self.max_tile_size:
            raise ConfigError(
                f"overlap ({self.overlap}) must be smaller than max_tile_size "
                f"({self.max_tile_size}), otherwise tiles never advance.",
                "Typical ratio is an overlap of 1/8 to 1/4 of the tile size, "
                f"e.g. --overlap {self.max_tile_size // 8}.",
            )
        if self.device not in {"auto", "cuda", "mps", "cpu"}:
            raise ConfigError(
                f"Unknown device {self.device!r}.",
                "Choose one of: auto, cuda, mps, cpu.",
            )
        if self.feather not in {"cosine", "linear"}:
            raise ConfigError(f"Unknown feather mode {self.feather!r}.")
        if self.colormap not in {"viridis", "turbo"}:
            raise ConfigError(f"Unknown colormap {self.colormap!r}.")
        low, high = self.stretch_percentiles
        if not 0.0 <= low < high <= 100.0:
            raise ConfigError(
                f"stretch_percentiles must satisfy 0 <= low < high <= 100 "
                f"(got {self.stretch_percentiles})."
            )
        if not 0.0 < self.memory_safety_fraction <= 1.0:
            raise ConfigError(
                "memory_safety_fraction must be in (0, 1] "
                f"(got {self.memory_safety_fraction})."
            )

    @property
    def resolved_model_id(self) -> str:
        """Hugging Face repo id actually loaded for this run."""
        return self.model_id or MODEL_IDS[self.model_size]

    @property
    def stride(self) -> int:
        """Distance between the origins of consecutive tiles, in pixels."""
        return self.max_tile_size - self.overlap

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable copy for the metadata sidecar."""
        payload = dataclasses.asdict(self)
        payload["stretch_percentiles"] = list(self.stretch_percentiles)
        payload["extensions"] = list(self.extensions)
        payload["resolved_model_id"] = self.resolved_model_id
        return payload


def _coerce(field_name: str, value: Any, target: Any) -> Any:
    """Coerce one loaded YAML value to the type its dataclass field declares.

    YAML round-trips ints, floats, bools and strings faithfully, but the two
    tuple-typed fields arrive as lists, and a user may reasonably write
    ``max_tile_size: "1024"``. This narrows those cases rather than letting a
    wrong type reach validation and produce a confusing message.

    Args:
        field_name: Name of the field, used only in the error message.
        value: Raw value from YAML or the CLI override mapping.
        target: The default value of the field, used as a type exemplar.

    Returns:
        The coerced value.

    Raises:
        ConfigError: If the value cannot be coerced.
    """
    try:
        if field_name == "stretch_percentiles":
            low, high = value  # type: ignore[misc]
            return (float(low), float(high))
        if field_name == "extensions":
            # A leading dot is optional, so "--extensions tif png" and
            # "extensions: [.tif, .png]" both work. Without this, a dotless
            # entry would silently match nothing, since the batch walker
            # compares against Path.suffix.
            normalised = []
            for item in value:
                text = str(item).strip().lower()
                normalised.append(text if text.startswith(".") else f".{text}")
            return tuple(normalised)
        if isinstance(target, bool):
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"true", "yes", "1"}:
                    return True
                if lowered in {"false", "no", "0"}:
                    return False
                raise ValueError(value)
            return bool(value)
        if isinstance(target, int):
            return int(value)
        if isinstance(target, float):
            return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"Config value for {field_name!r} is not valid: {value!r}."
        ) from exc
    return value


def load_config(
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Stage1Config:
    """Build a :class:`Stage1Config` from a YAML file plus CLI overrides.

    Args:
        config_path: Path to a YAML file of ``field: value`` pairs. Unknown
            keys are rejected rather than ignored, so a typo in a config file
            fails fast instead of silently leaving a default in place.
        overrides: Mapping of field name to value, applied last. Entries whose
            value is ``None`` are dropped, which lets the CLI pass every flag
            unconditionally and have "flag not given" mean "don't override".

    Returns:
        A validated, frozen config.

    Raises:
        ConfigError: If the file is missing, is not valid YAML, is not a
            mapping, or contains unknown or invalid keys.
    """
    values: dict[str, Any] = {}
    valid_fields = {f.name: f for f in dataclasses.fields(Stage1Config)}

    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise ConfigError(
                f"Config file not found: {path}",
                "Pass --config with a path to a YAML file, or omit it to use "
                "built-in defaults.",
            )
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Config file {path} is not valid YAML: {exc}") from exc
        except OSError as exc:
            raise ConfigError(f"Config file {path} could not be read: {exc}") from exc

        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ConfigError(
                f"Config file {path} must contain a top-level mapping, "
                f"got {type(raw).__name__}."
            )
        for key, value in raw.items():
            if key not in valid_fields:
                raise ConfigError(
                    f"Unknown config key {key!r} in {path}.",
                    f"Valid keys: {', '.join(sorted(valid_fields))}.",
                )
            values[key] = _coerce(key, value, _default_of(valid_fields[key]))

    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if key not in valid_fields:
            raise ConfigError(f"Unknown config override {key!r}.")
        values[key] = _coerce(key, value, _default_of(valid_fields[key]))

    return Stage1Config(**values)


def _default_of(dc_field: dataclasses.Field[Any]) -> Any:
    """Return a dataclass field's default value, as a type exemplar for coercion."""
    if dc_field.default is not dataclasses.MISSING:
        return dc_field.default
    if dc_field.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return dc_field.default_factory()  # type: ignore[misc]
    return None
