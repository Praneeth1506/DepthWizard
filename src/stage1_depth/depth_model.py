"""Depth Anything V2 wrapper.

Thin, deliberately: everything that can be reasoned about without a checkpoint
(tiling, stitching, I/O, outputs) lives in other modules so it stays testable.
What is left here is checkpoint loading, one forward pass, and turning failures
into messages a user can act on.

Output convention, which matters more than it looks: Depth Anything V2 predicts
a **disparity-like relative depth** — larger values are *nearer the camera*.
For nadir overhead imagery "nearer the camera" means "higher above the ground",
so larger values correspond to greater elevation, which is the orientation
Stage 2 wants. The values remain unitless and are defined only up to an
arbitrary per-image scale and shift. Nothing downstream may treat them as
metres. See ``docs/PROJECT_CONTEXT.md`` section 2 for why this is not a
formality: for satellite geometry, the relationship between relative depth and
true height is not even proportional, which is the entire reason Stage 2 exists.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from .config import Stage1Config
from .device import DeviceInfo
from .errors import InferenceError, ModelLoadError
from .logging_utils import get_logger

__all__ = [
    "DepthAnythingV2",
    "DEPTH_CONVENTION",
    "RESAMPLE_MODE",
    "RESAMPLE_ALIGN_CORNERS",
]

logger = get_logger(__name__)

#: Recorded verbatim in every metadata sidecar so that a future reader of the
#: ``.npy`` files never has to guess which way is up.
DEPTH_CONVENTION: str = (
    "relative_inverse_depth; unitless; larger = nearer the sensor = higher "
    "elevation for nadir imagery; valid only up to an arbitrary per-image "
    "affine transform; NOT metric"
)


#: How a tile's prediction is resampled from the model's native output
#: resolution back to the tile's own pixel grid. Deliberately **not** a config
#: option: it changes output values, so making it variable would turn it into a
#: confound in Stage 2 validation, where two runs could differ for a reason
#: nobody recorded. It is fixed here and written into every sidecar instead, so
#: a run is still reproducible without being tunable.
RESAMPLE_MODE: str = "bicubic"

#: Matches the resampling convention used throughout; see :data:`RESAMPLE_MODE`.
RESAMPLE_ALIGN_CORNERS: bool = False


class DepthAnythingV2:
    """Loaded Depth Anything V2 checkpoint with a tile-level predict method.

    The checkpoint is loaded once and reused across every tile and every file
    in a batch — reloading per image would dominate runtime for the Large
    checkpoint.

    Attributes:
        config: The run config this model was built from.
        device: Resolved device information.
        model_id: Hugging Face repo id actually loaded.
    """

    def __init__(self, config: Stage1Config, device: DeviceInfo) -> None:
        """Load the processor and model onto the selected device.

        Args:
            config: Run config; supplies the checkpoint id and precision.
            device: Device to place the model on.

        Raises:
            ModelLoadError: If the checkpoint cannot be fetched or built. The
                message distinguishes the common causes (no network and no
                cache, versus a bad repo id) because they need different fixes.
        """
        self.config = config
        self.device = device
        self.model_id = config.resolved_model_id

        # Imported lazily so that `--help`, config validation and the tiling
        # unit tests never pay transformers' import cost.
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:  # pragma: no cover - environment failure
            raise ModelLoadError(
                f"transformers is not importable: {exc}",
                "Install the pinned dependencies: pip install -r requirements.txt",
            ) from exc

        logger.info("Loading %s ...", self.model_id)
        try:
            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        except OSError as exc:
            raise ModelLoadError(
                f"Could not load checkpoint {self.model_id!r}: {exc}",
                "This usually means no network access and nothing in the "
                "Hugging Face cache. Pre-download once while online with: "
                f"python -c \"from transformers import AutoModelForDepthEstimation as M; "
                f"M.from_pretrained('{self.model_id}')\", or set HF_HOME to a "
                "directory that already holds the checkpoint. For a quick "
                "offline-friendly run, try --model-size small.",
            ) from exc
        except ImportError as exc:
            # transformers 5.x builds Depth Anything's image processor on
            # torchvision, so a torch-only environment fails here rather than
            # at the top-level import.
            raise ModelLoadError(
                f"A dependency needed to preprocess images is missing: {exc}",
                "Install the pinned dependencies, which include torchvision: "
                "pip install -r requirements.txt",
            ) from exc
        except (ValueError, KeyError) as exc:
            raise ModelLoadError(
                f"Checkpoint {self.model_id!r} could not be built into a depth "
                f"model: {exc}",
                "Check the model id and that the installed transformers "
                "version supports Depth Anything V2.",
            ) from exc

        self._model.eval()
        self._model.to(device.torch_device)
        if device.half_precision:
            self._model.half()

        logger.info(
            "Model ready: %s (%.1fM parameters) on %s",
            self.model_id,
            sum(p.numel() for p in self._model.parameters()) / 1e6,
            device.describe(),
        )

    @property
    def parameter_count(self) -> int:
        """Total number of model parameters, recorded in the sidecar."""
        return int(sum(p.numel() for p in self._model.parameters()))

    def provenance(self) -> dict[str, Any]:
        """Collect everything identifying *which exact weights* produced a run.

        A model id alone is not reproducible: Hugging Face repos are mutable,
        so ``Depth-Anything-V2-Large-hf`` can mean different weights on
        different days. ``huggingface_revision_sha`` pins the actual revision.

        The key is named for its origin rather than called a bare "commit
        hash", because the sidecar also records *this project's* git commit
        (``code.git_commit``) and the two must never be confused — see
        :mod:`stage1_depth.provenance`.

        Library versions are deliberately **not** reported here; they belong to
        the environment, not the model, and are recorded once under the
        sidecar's ``environment`` block.

        Returns:
            JSON-serialisable provenance for the metadata sidecar. Fields that
            cannot be determined are present with a ``None`` value rather than
            omitted, so their absence is visible rather than ambiguous.
        """
        commit = None
        source = None
        for attribute, holder in (
            ("_commit_hash", self._model.config),
            ("_commit_hash", self._model),
            ("commit_hash", self._model.config),
        ):
            commit = getattr(holder, attribute, None)
            if commit:
                source = f"transformers {type(holder).__name__}.{attribute}"
                break

        if not commit:
            logger.warning(
                "Could not resolve the Hugging Face revision for %s; the "
                "sidecar will record the model id without a pinned revision. "
                "This happens when weights are loaded from a local directory "
                "or a cache with no recorded revision.",
                self.model_id,
            )

        config_dict = self._model.config.to_dict()
        return {
            "model_id": self.model_id,
            "model_size": self.config.model_size,
            "huggingface_repo": self.model_id,
            "huggingface_revision_sha": commit or None,
            "huggingface_revision_source": source,
            "parameter_count": self.parameter_count,
            "architecture": config_dict.get("architectures"),
            "backbone": (config_dict.get("backbone_config") or {}).get(
                "model_type"
            ),
            "depth_convention": DEPTH_CONVENTION,
            # Output-affecting operations that are fixed rather than
            # configurable. Recorded because "not a config option" is not the
            # same as "not worth knowing" -- a future change to either of these
            # would move every number Stage 2 is fitted against.
            "tile_resample": {
                "mode": RESAMPLE_MODE,
                "align_corners": RESAMPLE_ALIGN_CORNERS,
            },
            "image_processor": self._processor_settings(),
        }

    def _processor_settings(self) -> dict[str, Any]:
        """Summarise the preprocessing the checkpoint applies to every tile.

        The processor resizes and normalises each tile before the forward pass,
        so its settings are as output-affecting as anything in our own config —
        and they come from the checkpoint, not from us, which is exactly why
        they need recording rather than assuming.

        Returns:
            JSON-serialisable preprocessing settings, best-effort. Keys absent
            from this checkpoint's processor are simply omitted.
        """
        wanted = (
            "size",
            "do_resize",
            "keep_aspect_ratio",
            "ensure_multiple_of",
            "resample",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
            "do_pad",
        )
        settings: dict[str, Any] = {}
        for key in wanted:
            if not hasattr(self._processor, key):
                continue
            value = getattr(self._processor, key)
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                value = str(value)
            settings[key] = value
        return settings

    def predict_tile(self, rgb_tile: np.ndarray) -> np.ndarray:
        """Run one forward pass and return depth at the tile's own resolution.

        The processor resizes the tile to the model's native input size; the
        prediction is then resampled back to the tile's exact shape with
        bicubic interpolation so the stitcher can place it pixel-for-pixel.

        Args:
            rgb_tile: ``uint8`` array of shape ``(height, width, 3)``.

        Returns:
            Float32 relative depth of shape ``(height, width)``. See
            :data:`DEPTH_CONVENTION` for what the values mean.

        Raises:
            ValueError: If the tile is not an ``(H, W, 3)`` uint8 array.
            InferenceError: If the forward pass fails, most commonly by running
                out of device memory.
        """
        if rgb_tile.ndim != 3 or rgb_tile.shape[2] != 3:
            raise ValueError(
                f"Expected an (H, W, 3) tile, got shape {rgb_tile.shape}."
            )
        if rgb_tile.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 tile, got {rgb_tile.dtype}.")

        height, width = rgb_tile.shape[:2]
        try:
            inputs = self._processor(images=rgb_tile, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(
                self.device.torch_device, dtype=self.device.dtype
            )
            with torch.inference_mode():
                outputs = self._model(pixel_values=pixel_values)
                predicted = outputs.predicted_depth
                if predicted.ndim == 3:
                    predicted = predicted.unsqueeze(1)
                resized = torch.nn.functional.interpolate(
                    predicted.float(),
                    size=(height, width),
                    mode=RESAMPLE_MODE,
                    align_corners=RESAMPLE_ALIGN_CORNERS,
                )
            return resized[0, 0].detach().to("cpu").numpy().astype(np.float32)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise InferenceError(
                f"GPU ran out of memory on a {width}x{height} tile: {exc}",
                "Re-run with a smaller --max-tile-size (e.g. 512), a smaller "
                "--model-size, or --device cpu.",
            ) from exc
        except RuntimeError as exc:
            message = str(exc).lower()
            if "out of memory" in message or "can't allocate" in message:
                raise InferenceError(
                    f"Ran out of memory on a {width}x{height} tile: {exc}",
                    "Re-run with a smaller --max-tile-size (e.g. 512) or a "
                    "smaller --model-size.",
                ) from exc
            raise InferenceError(
                f"Inference failed on a {width}x{height} tile: {exc}",
                "Re-run with --log-level DEBUG for the full trace.",
            ) from exc
