"""The Stage 1 -> Stage 2 handoff contract.

**Scope note: this module contains no Stage 2 logic and must not grow any.**
It exists so that the shape of the handoff is pinned down and reviewable now,
while Stage 2 is still unwritten. Everything here that is implemented is Stage
1's side of the contract (reading back artifacts Stage 1 itself wrote); the one
Stage 2 entry point is a documented signature that raises
:class:`NotImplementedError`.

Why pin it now: the calibration tiers described in ``docs/PROJECT_CONTEXT.md``
section 4 differ enormously in what they compute, but they need identical
*inputs* — a relative depth grid, a validity mask, and the georeferencing (or
an explicit statement that there is none). Fixing that here means Tier C can be
built against a stable contract without reopening Stage 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .errors import InputError

__all__ = ["DepthMapHandoff", "CalibrationTier", "calibrate_to_absolute_height"]

#: The three Stage 2 approaches, in the build order fixed in CLAUDE.md:
#: ``"srtm"`` = Tier C (SRTM/GCP anchoring regression, no training),
#: ``"im2elevation"`` = Tier B (pretrained baseline),
#: ``"rdah"`` = Tier A (RDAH-Net reimplementation, requires training).
CalibrationTier = Literal["srtm", "im2elevation", "rdah"]


@dataclass(frozen=True)
class DepthMapHandoff:
    """Everything Stage 2 needs from Stage 1, and nothing it does not.

    Attributes:
        relative_depth: Float32 ``(height, width)`` array of unitless relative
            depth. Larger values are nearer the sensor, i.e. higher elevation
            for nadir imagery. Valid only up to an arbitrary per-image affine
            transform — see
            :data:`stage1_depth.depth_model.DEPTH_CONVENTION`.
        source_image_path: The RGB input this depth came from. Stage 2 Tier A
            and Tier B both consume the RGB alongside the depth, so the link
            must survive the handoff.
        crs: Source CRS string, or ``None``.
        transform: Source affine geotransform 6-tuple, or ``None``.
        valid_mask: Boolean ``(height, width)`` array, ``True`` where the pixel
            carries real data. ``None`` means every pixel is valid. Stage 2
            must exclude invalid pixels from any regression fit; a nodata
            border left in an SRTM anchoring fit will bias the whole scene.
        metadata: The parsed Stage 1 JSON sidecar.
    """

    relative_depth: np.ndarray
    source_image_path: Path
    crs: str | None
    transform: tuple[float, float, float, float, float, float] | None
    valid_mask: np.ndarray | None
    metadata: dict[str, Any]

    @property
    def is_georeferenced(self) -> bool:
        """Whether Stage 2 may take its absolute-height branch.

        This is *the* branch point of the whole pipeline. When it is ``False``,
        Stage 2 can only produce a relative DSM, and no output derived from
        this image may be described in metres.
        """
        return self.crs is not None and self.transform is not None

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the depth grid."""
        return (int(self.relative_depth.shape[0]), int(self.relative_depth.shape[1]))

    @classmethod
    def from_metadata(cls, metadata_path: str | Path) -> DepthMapHandoff:
        """Reconstruct a handoff from a Stage 1 sidecar and its ``.npy``.

        This is Stage 1's side of the contract: it lets Stage 2 (and the
        validation tooling that will compute RMSE/MAE against LiDAR) pick up a
        completed run from disk without re-running inference.

        Args:
            metadata_path: Path to a ``*_stage1.json`` sidecar.

        Returns:
            The reconstructed handoff. ``valid_mask`` is always ``None`` here:
            Stage 1 records the *fraction* of invalid pixels in the sidecar but
            does not persist the mask itself, so a Stage 2 implementation that
            needs the mask should recompute it from the source raster's nodata
            or alpha band.

        Raises:
            InputError: If the sidecar or its depth array is missing or
                unreadable.
        """
        path = Path(metadata_path)
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise InputError(f"Could not read Stage 1 sidecar {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise InputError(f"Stage 1 sidecar {path} is not valid JSON: {exc}") from exc

        npy_path = Path(metadata.get("outputs", {}).get("npy", ""))
        if not npy_path.is_file():
            raise InputError(
                f"Depth array referenced by {path} is missing: {npy_path}",
                "Re-run Stage 1 for this image, or move the .npy back beside "
                "its sidecar.",
            )

        source = metadata.get("input", {})
        transform = source.get("transform")
        return cls(
            relative_depth=np.load(npy_path),
            source_image_path=Path(source.get("path", "")),
            crs=source.get("crs"),
            transform=tuple(transform) if transform else None,  # type: ignore[arg-type]
            valid_mask=None,
            metadata=metadata,
        )


def calibrate_to_absolute_height(
    handoff: DepthMapHandoff,
    tier: CalibrationTier = "srtm",
    **tier_options: Any,
) -> np.ndarray:
    """Convert relative depth to absolute height (**Stage 2, not implemented here**).

    Declared here only to fix the signature Stage 2 will satisfy. Implementing
    it belongs in ``src/stage2_calibration/``; do not add the body here.

    Contract:

    * When ``handoff.is_georeferenced`` is ``True``, returns a **DSM in metres**
      on the same grid as ``handoff.relative_depth``, referenced to the datum of
      the DEM used for anchoring.
    * When it is ``False``, the georeferenced tiers are unavailable and the only
      legitimate result is a normalised **relative** DSM. No caller may label
      that output with a unit.

    Args:
        handoff: The Stage 1 product to calibrate.
        tier: Which approach to use. ``"srtm"`` (Tier C) needs no training and
            is capped by SRTM's own ~16 m vertical accuracy — results from it
            must never be presented as sub-metre. ``"im2elevation"`` (Tier B)
            uses pretrained weights. ``"rdah"`` (Tier A) requires a trained
            checkpoint.
        **tier_options: Tier-specific settings, e.g. a DEM source path and
            regression model for ``"srtm"``, or a checkpoint path for the
            learned tiers.

    Returns:
        A float32 ``(height, width)`` array on the same grid as the input.

    Raises:
        NotImplementedError: Always, in Stage 1.
    """
    raise NotImplementedError(
        "Stage 2 calibration is not implemented. Stage 1 produces unitless "
        "relative depth only; see CLAUDE.md for the Tier C -> B -> A build "
        "order."
    )
