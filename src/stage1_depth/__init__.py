"""Stage 1 of the single-view RGB to 3D elevation pipeline.

Extracts dense **relative** depth from a single RGB remote sensing image using
Depth Anything V2, and writes it in the forms Stage 2 and the validation
tooling need. Everything this package produces is unitless: converting relative
depth to metres is Stage 2's job and is not possible here, by construction.

Typical library use::

    from stage1_depth import load_config, run_batch

    config = load_config("configs/default.yaml", {"model_size": "small"})
    summary = run_batch("sample_data/", "outputs/", config)

For the command line, see ``run_stage1.py`` at the repository root.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import MODEL_IDS, Stage1Config, load_config
from .depth_model import DEPTH_CONVENTION, DepthAnythingV2
from .device import DeviceInfo, select_device
from .errors import (
    ConfigError,
    ImageTooLargeError,
    InferenceError,
    InputError,
    ModelLoadError,
    OutputError,
    Stage1Error,
    UnreadableImageError,
    UnsupportedImageError,
)
from .interfaces import DepthMapHandoff
from .io_utils import LoadedImage, discover_inputs, load_image
from .logging_utils import configure_logging, get_logger
from .pipeline import BatchSummary, Stage1Result, process_image, run_batch
from .tiling import FeatheredStitcher, Tile, TilePlan, plan_tiles, stitch_tiles

__all__ = [
    "__version__",
    "MODEL_IDS",
    "Stage1Config",
    "load_config",
    "DEPTH_CONVENTION",
    "DepthAnythingV2",
    "DeviceInfo",
    "select_device",
    "Stage1Error",
    "ConfigError",
    "InputError",
    "UnreadableImageError",
    "UnsupportedImageError",
    "ImageTooLargeError",
    "ModelLoadError",
    "InferenceError",
    "OutputError",
    "DepthMapHandoff",
    "LoadedImage",
    "load_image",
    "discover_inputs",
    "configure_logging",
    "get_logger",
    "BatchSummary",
    "Stage1Result",
    "process_image",
    "run_batch",
    "Tile",
    "TilePlan",
    "FeatheredStitcher",
    "plan_tiles",
    "stitch_tiles",
]
