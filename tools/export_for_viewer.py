#!/usr/bin/env python3
r"""Package a height map and its imagery into a scene the Stage 3 viewer loads.

The viewer deliberately knows nothing about GAMUS, Stage 1 or Stage 2. It reads
a grid of heights and a texture. This script is the only place that knows where
those came from, which keeps the renderer usable for both the relative and the
georeferenced branch, exactly as the pipeline architecture intends.

Two things happen here that must not happen in the browser:

* **Masked fill becomes NaN.** DC tiles carry a ``-5.000`` fill value. Handed
  to the renderer raw it would draw a five-metre pit that reads as a quarry.
  Converting it to NaN lets the mesh represent it as absent rather than low.
* **Units are recorded and carried.** A relative depth map is unitless; the
  viewer must never label it in metres. The unit string travels with the data
  so the UI cannot guess wrong.

Usage::

    python tools/export_for_viewer.py \\
        --height outputs/DC_01_25_tierc.npy --units metres \\
        --texture sample_data/DC_01_25.png \\
        --labels sample_data/DC_01_25_labels.npy \\
        --output src/stage3_render/scenes/DC_01_25
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

__all__ = ["export_scene", "main"]

#: Scene payload layout version, bumped on an incompatible change.
SCENE_SCHEMA_VERSION = "1.0"


def _scene_lighting(
    georeferencing: dict[str, Any] | None, width: int, height: int
) -> dict[str, Any] | None:
    """Return the cosmetic lighting block for a scene, or ``None``.

    Kept behind a local import and a broad except: a missing ``astral``, or a
    checkout without the platform package, must degrade to the viewer's fixed
    fallback sun rather than stop a scene being exported. Lighting is the least
    important thing this function could fail at.

    Args:
        georeferencing: The scene's ``{"crs", "transform"}`` block, or ``None``.
        width: Raster width in pixels.
        height: Raster height in pixels.

    Returns:
        The lighting block, or ``None`` when unavailable or not georeferenced.
    """
    try:
        import sys

        src = str(Path(__file__).resolve().parents[1] / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        from webapp.sun import lighting_for_scene

        return lighting_for_scene(georeferencing, width, height)
    except Exception:  # noqa: BLE001 - cosmetic; never block an export
        return None


def export_scene(
    height_path: Path,
    texture_path: Path,
    output_dir: Path,
    units: str,
    labels_path: Path | None = None,
    apply_masking: bool = True,
    provenance: dict[str, Any] | None = None,
    invalid_from: Path | None = None,
    pixel_size_m: float | None = None,
    accuracy_context: dict[str, Any] | None = None,
    georeferencing: dict[str, Any] | None = None,
    class_mask: Any = None,
) -> dict[str, Any]:
    """Write a viewer scene from a height raster and a texture.

    Args:
        height_path: ``.npy`` of per-pixel heights.
        texture_path: RGB image covering the same grid.
        output_dir: Directory to write ``height.bin``, ``texture.png`` and
            ``scene.json`` into.
        units: ``"metres"`` for calibrated output, ``"relative"`` for raw
            Stage 1 depth. Recorded verbatim and shown in the UI.
        labels_path: Optional ``.npy`` of semantic labels, used only to report
            coverage in the scene metadata.
        apply_masking: Convert masked fill pixels to NaN so the mesh can treat
            them as absent. Leave on unless deliberately inspecting raw output.
        provenance: Extra provenance to embed.
        invalid_from: Optional raster that *defines* which pixels are invalid,
            when that information does not live in the height raster itself.
            This matters more than it sounds. A Tier C prediction is defined
            everywhere the imagery is, so masking it against itself finds
            nothing -- the ``-5.000`` fill is an artifact of the GAMUS ground
            truth, not of the prediction. Pass the ground-truth nDSM here to
            punch holes where the truth is unknown, or leave it unset to render
            the prediction everywhere.
        pixel_size_m: Ground sample distance in metres per pixel. **Required
            for slope measurement**: a slope is a vertical distance over a
            horizontal one, and with pixel size unknown the horizontal leg has
            no length. Left unset, the viewer disables slope rather than
            inventing a scale. GAMUS is 0.33 m/px.
        accuracy_context: Optional measured error for this scene (e.g. RMSE
            against a reference), shown beside measurements so a reading is not
            presented as exact.
        class_mask: Optional per-pixel land-cover class ids, same shape as the
            heights. Written as raw uint8 beside them and declared in
            ``scene.json``. The viewer uses it to decide which height
            discontinuities become walls -- buildings yes, tree canopy no. This
            is the seam a segmentation model plugs into; nothing here produces
            or interprets classes, it only carries them.
        georeferencing: Optional ``{"crs": ..., "transform": [a, b, c, d, e, f]}``
            from the source raster, recorded so the scene can later be written
            back out as a GeoTIFF that lands in the right place. Omitted for
            imagery that carried none -- and omitted is the only honest value
            there, since nothing downstream may invent one.

    Returns:
        The scene metadata that was written.

    Raises:
        FileNotFoundError: If an input is missing.
        ValueError: If the height raster and texture disagree on shape.
    """
    from PIL import Image

    for path in (height_path, texture_path):
        if not path.is_file():
            raise FileNotFoundError(f"Input not found: {path}")

    heights = np.load(height_path).astype(np.float32)
    if heights.ndim != 2:
        raise ValueError(f"{height_path.name}: expected a 2-D height raster, got {heights.shape}")

    with Image.open(texture_path) as handle:
        texture_size = (handle.width, handle.height)
        texture = handle.convert("RGB")
        if texture_size != (heights.shape[1], heights.shape[0]):
            raise ValueError(
                f"Texture is {texture_size[0]}x{texture_size[1]} but the height "
                f"raster is {heights.shape[1]}x{heights.shape[0]}. They must cover "
                "the same grid, or the texture will not align with the mesh."
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        texture.save(output_dir / "texture.png", format="PNG", optimize=True)

    masked_pixels = 0
    mask_rule: dict[str, Any] | None = None
    mask_source = "self"
    if apply_masking:
        from validation import MaskRule, apply_mask

        rule = MaskRule()
        if invalid_from is not None:
            if not invalid_from.is_file():
                raise FileNotFoundError(f"--invalid-from not found: {invalid_from}")
            reference = np.load(invalid_from).astype(np.float32)
            if reference.shape != heights.shape:
                raise ValueError(
                    f"--invalid-from raster is {reference.shape} but the height "
                    f"raster is {heights.shape}; they must cover the same grid."
                )
            mask_source = str(invalid_from)
        else:
            reference = heights
        outcome = apply_mask(reference, None, rule)
        invalid = ~outcome.valid
        masked_pixels = int(invalid.sum())
        heights = heights.copy()
        heights[invalid] = np.nan
        mask_rule = rule.to_dict()

    finite = np.isfinite(heights)
    label_coverage = None
    if labels_path and labels_path.is_file():
        labels = np.load(labels_path)
        values, counts = np.unique(labels, return_counts=True)
        label_coverage = {int(v): int(c) for v, c in zip(values, counts, strict=True)}

    (output_dir / "height.bin").write_bytes(heights.astype("<f4").tobytes())
    if class_mask is not None:
        if class_mask.shape != heights.shape:
            raise ValueError(
                f"class_mask {class_mask.shape} must match heights {heights.shape}")
        (output_dir / "class_mask.bin").write_bytes(
            class_mask.astype("uint8").tobytes())

    scene: dict[str, Any] = {
        "schema_version": SCENE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "name": height_path.stem,
        "width": int(heights.shape[1]),
        "height": int(heights.shape[0]),
        "units": units,
        # Spelled out because the viewer shows it verbatim next to any readout.
        "units_label": "m" if units == "metres" else "relative (unitless)",
        "pixel_size_m": float(pixel_size_m) if pixel_size_m else None,
        "accuracy_context": accuracy_context,
        # Present only when the source raster actually carried it. Absence here
        # is meaningful: it is what makes the exported GeoTIFF state no CRS.
        "georeferencing": georeferencing,
        # Cosmetic sun position for the viewer's shadows, real for this ground
        # when the scene is georeferenced and absent otherwise. It lights the
        # surface; it says nothing about how good the surface is. See
        # src/webapp/sun.py for the honesty boundary this sits behind.
        # Present only when a land-cover mask was supplied. Absence is the
        # normal case and means the viewer walls every qualifying edge.
        "class_mask_file": "class_mask.bin" if class_mask is not None else None,
        "lighting": _scene_lighting(
            georeferencing, int(heights.shape[1]), int(heights.shape[0])),
        "is_metric": units == "metres",
        "height_file": "height.bin",
        "height_dtype": "float32-le",
        "texture_file": "texture.png",
        "statistics": {
            "min": float(np.nanmin(heights)) if finite.any() else None,
            "max": float(np.nanmax(heights)) if finite.any() else None,
            "mean": float(np.nanmean(heights)) if finite.any() else None,
            "valid_pixels": int(finite.sum()),
            "invalid_pixels": int((~finite).sum()),
        },
        "masking": {
            "applied": apply_masking,
            "rule": mask_rule,
            "pixels_masked_to_nan": masked_pixels,
            "invalidity_source": mask_source,
            "note": (
                "Masked fill (e.g. the DC -5.000 value) is stored as NaN so the "
                "renderer can show it as absent. It must never be drawn at its "
                "raw value, which would look like a real depression."
            ),
        },
        "label_coverage": label_coverage,
        "source": {
            "height": str(height_path),
            "texture": str(texture_path),
            "labels": str(labels_path) if labels_path else None,
        },
        "provenance": provenance or {},
    }
    (output_dir / "scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    return scene


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="export_for_viewer.py",
        description="Package a height raster plus imagery into a Stage 3 viewer scene.",
    )
    parser.add_argument("--height", required=True, help="Height raster .npy.")
    parser.add_argument("--texture", required=True, help="RGB image for the same grid.")
    parser.add_argument("--output", required=True, help="Scene output directory.")
    parser.add_argument("--units", required=True, choices=("metres", "relative"),
                        help="'metres' for calibrated output; 'relative' for raw "
                             "Stage 1 depth, which the viewer will refuse to label "
                             "with a unit.")
    parser.add_argument("--labels", default=None, help="Optional semantic label .npy.")
    parser.add_argument("--pixel-size", type=float, default=None, metavar="M",
                        help="Ground sample distance in metres per pixel (GAMUS: 0.33). "
                             "Without it the viewer disables slope measurement, since "
                             "an angle cannot be computed without a horizontal scale.")
    parser.add_argument("--invalid-from", default=None, metavar="NPY",
                        help="Raster that defines which pixels are invalid. Needed "
                             "when rendering a PREDICTION, whose own values contain "
                             "no fill marker: pass the ground-truth nDSM to punch "
                             "holes where the truth is unknown.")
    parser.add_argument("--no-masking", action="store_true",
                        help="Do not convert masked fill to NaN. Only for inspecting "
                             "raw output; fill will render as terrain.")
    parser.add_argument("--index", action="store_true",
                        help="Also refresh scenes/index.json so the viewer lists this scene.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Export one scene.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``2`` on a reportable failure.
    """
    args = build_parser().parse_args(argv)
    output = Path(args.output).expanduser()
    try:
        scene = export_scene(
            Path(args.height).expanduser(), Path(args.texture).expanduser(), output,
            args.units, Path(args.labels).expanduser() if args.labels else None,
            apply_masking=not args.no_masking,
            invalid_from=Path(args.invalid_from).expanduser() if args.invalid_from else None,
            pixel_size_m=args.pixel_size,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 2

    print(f"Scene '{scene['name']}' -> {output}")
    print(f"  {scene['width']}x{scene['height']}, units={scene['units']}, "
          f"masked to NaN={scene['masking']['pixels_masked_to_nan']:,}")

    if args.index:
        scenes_dir = output.parent
        entries = []
        for candidate in sorted(scenes_dir.iterdir()):
            meta = candidate / "scene.json"
            if meta.is_file():
                data = json.loads(meta.read_text(encoding="utf-8"))
                entries.append({"dir": candidate.name, "name": data["name"],
                                "units": data["units"],
                                "width": data["width"], "height": data["height"]})
        (scenes_dir / "index.json").write_text(
            json.dumps({"scenes": entries}, indent=2) + "\n", encoding="utf-8")
        print(f"  index.json updated ({len(entries)} scene(s))")
    shutil.rmtree(output / "__pycache__", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
