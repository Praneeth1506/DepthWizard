"""Land-cover segmentation for the renderer, with a hard resolution guard.

Produces a six-class GAMUS mask that tells Stage 3 which regions are buildings
(extrude walls at the footprint), which are tree canopy (leave rounded) and
which are water or ground (leave flat). Nothing here feeds a reported number:
the mask shapes geometry, never a height, a slope or an accuracy figure.

**The guard is the important part.** The head was trained at GAMUS's 0.33 m/px
and its building IoU is flat to about 2.6 m/px, 0.381 at 5.3 m and **0.023 at
9.9 m** -- at 10 m a building spans one to three pixels and the features simply
are not in the image. Confirmed on a real Sentinel-2 scene of Madrid, where it
labelled the dense urban core as tree. So above :data:`MAX_PIXEL_SIZE_M` this
module refuses to run and returns the reason, which the viewer shows. A model
that states its own operating envelope is worth more than one that quietly
returns nonsense.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CLASS_NAMES",
    "BUILDING_CLASS",
    "MAX_PIXEL_SIZE_M",
    "MaskResult",
    "head_path",
    "segment",
]

logger = logging.getLogger("webapp.segmentation")

#: GAMUS classes, 1-indexed. 0 means unlabeled and is never predicted.
CLASS_NAMES = ["ground", "low-vegetation", "building", "water", "road", "tree"]

#: The one class that produces walls.
BUILDING_CLASS = 3

#: Coarsest ground sample distance the head is validated for, in metres.
#: Chosen from the measured degradation curve: building IoU holds to 2.64 m and
#: has fallen by a third at 5.28 m. See this module's docstring.
MAX_PIXEL_SIZE_M: float = 2.5

#: Encoder input size. DINOv2 uses 14 px patches, so 518 is 37 patches a side.
_INPUT = 518

#: ImageNet statistics, which DINOv2 was normalised with.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class MaskResult:
    """The outcome of asking for a mask.

    Attributes:
        mask: Per-pixel class ids 1..6, or ``None`` when none was produced.
        source: ``"model"``, ``"ground-truth"`` or ``"none"``.
        reason: Human-readable explanation, shown in the interface. Always set
            when ``mask`` is ``None``, because silence teaches a viewer nothing.
    """

    mask: np.ndarray | None
    source: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serialisable description for ``scene.json``."""
        payload: dict[str, Any] = {"source": self.source, "reason": self.reason}
        if self.mask is not None:
            share = {
                name: round(float((self.mask == i + 1).mean()), 4)
                for i, name in enumerate(CLASS_NAMES)
            }
            payload["class_share"] = share
            payload["building_fraction"] = share["building"]
        return payload


def head_path() -> Path:
    """Return the trained head's location in the repository."""
    return Path(__file__).resolve().parents[2] / "models" / "segmentation" / "gamus_head.pt"


def guard_reason(pixel_size_m: float | None) -> str | None:
    """Explain why segmentation cannot run at this resolution, if it cannot.

    Args:
        pixel_size_m: Ground sample distance, or ``None`` when unknown.

    Returns:
        The reason, or ``None`` when segmentation may proceed.
    """
    if pixel_size_m is None or not (pixel_size_m > 0):
        return ("Segmentation needs a known ground sample distance to decide "
                "whether it is inside its validated range, and this scene "
                "records none.")
    if pixel_size_m > MAX_PIXEL_SIZE_M:
        return (
            f"Segmentation disabled — {pixel_size_m:g} m/px is below this "
            f"model's validated working resolution of {MAX_PIXEL_SIZE_M:g} m/px "
            "(building IoU falls from 0.77 to 0.02 across that range, because a "
            "building spans one to three pixels at 10 m). No mask, so no walls."
        )
    return None


def _predict(rgb: np.ndarray, window: int = 1024, overlap: int = 256) -> np.ndarray:
    """Run the frozen encoder and trained head over a whole raster.

    Overlapping windows with averaged logits, so window seams do not become
    class boundaries.

    Args:
        rgb: ``H x W x 3`` uint8 imagery.
        window: Window size in source pixels.
        overlap: Overlap between windows, in source pixels.

    Returns:
        ``H x W`` uint8 class ids, 1..6.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForDepthEstimation

    state = torch.load(head_path(), map_location="cpu", weights_only=False)
    grid = state["grid"]

    class Head(nn.Module):
        """Mirror of the trained head's architecture."""

        def __init__(self, in_channels: int) -> None:
            """Args: in_channels: Frozen-encoder feature channels."""
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 256, 3, padding=1),
                nn.BatchNorm2d(256), nn.GELU(),
                nn.Conv2d(256, 128, 3, padding=1),
                nn.BatchNorm2d(128), nn.GELU(),
                nn.Conv2d(128, len(CLASS_NAMES), 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Args: x: Features. Returns: class logits."""
            return self.net(x)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = AutoModelForDepthEstimation.from_pretrained(
        "depth-anything/Depth-Anything-V2-Small-hf").backbone
    encoder.to(device).eval()
    head = Head(state["in_channels"])
    head.load_state_dict(state["head"])
    head.to(device).eval()

    mean = torch.tensor(_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_STD).view(1, 3, 1, 1)
    height, width = rgb.shape[:2]
    logits = np.zeros((len(CLASS_NAMES), height, width), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)
    step = max(1, window - overlap)

    with torch.no_grad():
        for r0 in range(0, max(1, height - overlap), step):
            for c0 in range(0, max(1, width - overlap), step):
                r1, c1 = min(r0 + window, height), min(c0 + window, width)
                rs, cs = max(0, r1 - window), max(0, c1 - window)
                patch = np.ascontiguousarray(rgb[rs:r1, cs:c1])
                x = torch.from_numpy(patch).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                x = F.interpolate(x, size=(_INPUT, _INPUT), mode="bilinear",
                                  align_corners=False)
                x = ((x - mean) / std).to(device)
                feats = []
                for f in encoder(x).feature_maps[-3:]:
                    if f.dim() == 3:
                        # Drop the CLS token, which has no spatial position.
                        f = f[:, 1:, :]
                        f = f.permute(0, 2, 1).reshape(1, f.shape[2], grid, grid)
                    feats.append(f)
                out = head(torch.cat(feats, dim=1))
                out = F.interpolate(out, size=(r1 - rs, c1 - cs),
                                    mode="bilinear", align_corners=False)
                logits[:, rs:r1, cs:c1] += out[0].cpu().numpy()
                weight[rs:r1, cs:c1] += 1.0

    weight[weight == 0] = 1.0
    logits /= weight
    return (logits.argmax(0) + 1).astype(np.uint8)


def segment(rgb: np.ndarray, pixel_size_m: float | None) -> MaskResult:
    """Produce a land-cover mask for imagery, or explain why not.

    Args:
        rgb: ``H x W x 3`` uint8 imagery.
        pixel_size_m: Ground sample distance in metres, or ``None``.

    Returns:
        A :class:`MaskResult`. A ``None`` mask is a normal outcome and always
        carries a reason.
    """
    blocked = guard_reason(pixel_size_m)
    if blocked:
        return MaskResult(None, "none", blocked)
    if not head_path().is_file():
        return MaskResult(None, "none",
                          "No segmentation head is installed, so no land-cover "
                          "mask was produced and no walls were extruded.")
    try:
        mask = _predict(rgb)
    except Exception as exc:  # noqa: BLE001 - a scene must still render
        logger.warning("Segmentation failed: %s", exc)
        return MaskResult(None, "none",
                          f"Segmentation could not run ({exc}); the scene is "
                          "rendered without walls.")
    return MaskResult(
        mask, "model",
        f"Land cover predicted by this project's own head, trained on GAMUS "
        f"labels over a frozen Depth Anything V2 encoder (building IoU 0.77 on "
        f"held-out GAMUS tiles at {pixel_size_m:g} m/px). It is a prediction, "
        "not a measurement.")
