#!/usr/bin/env python3
"""Attach a land-cover mask to each scene, or record why it has none.

Three outcomes, and the interface must be able to tell them apart:

* **ground-truth** -- a prepared GAMUS scene whose LiDAR-derived labels we
  already hold. Not a prediction.
* **model** -- predicted by this project's own head. A prediction, and labelled
  as one.
* **none** -- the resolution guard fired, or no source was available. The reason
  is recorded and shown, because a blank panel teaches a viewer nothing.

Usage:
    ./.venv/bin/python tools/segment_scenes.py --work-dir demo_data [--scene ID]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webapp.segmentation import CLASS_NAMES, MaskResult, guard_reason, segment  # noqa: E402

#: Prepared scenes whose source tile we hold ground-truth labels for. Keyed by
#: the scene's recorded source filename so a rename cannot silently mismatch.
GROUND_TRUTH = {
    "NYC_22836.png": "sample_data/NYC_22836_labels.npy",
    "NYC_22835.png": "sample_data/NYC_22835_labels.npy",
    "DC_01_25.png": "sample_data/DC_01_25_labels.npy",
    "DC_04_23.png": "sample_data/DC_04_23_labels.npy",
    "PHL_0451.png": "sample_data/PHL_0451_labels.npy",
    "PHL_0496.png": "sample_data/PHL_0496_labels.npy",
}


def resolve(scene_dir: Path, meta: dict) -> MaskResult:
    """Decide and produce this scene's mask.

    Args:
        scene_dir: The scene's directory.
        meta: Its parsed ``scene.json``.

    Returns:
        The mask and its provenance.
    """
    pixel_size = meta.get("pixel_size_m")
    source_name = (meta.get("provenance") or {}).get("source_filename")

    truth = GROUND_TRUTH.get(source_name or "")
    if truth and Path(truth).is_file():
        labels = np.load(truth).astype(np.uint8)
        if labels.shape == (meta["height"], meta["width"]):
            return MaskResult(
                labels, "ground-truth",
                "Land cover from this tile's own GAMUS labels, derived from "
                "LiDAR and hand-checked by the dataset's authors. These are "
                "measured, not predicted.")

    blocked = guard_reason(pixel_size)
    if blocked:
        return MaskResult(None, "none", blocked)

    texture = scene_dir / meta.get("texture_file", "texture.png")
    if not texture.is_file():
        return MaskResult(None, "none",
                          "The scene has no texture to segment.")
    rgb = np.asarray(Image.open(texture).convert("RGB"))
    return segment(rgb, pixel_size)


def apply(scene_dir: Path, *, dry_run: bool) -> str:
    """Write one scene's mask and metadata. Returns a one-line outcome."""
    meta_path = scene_dir / "scene.json"
    if not meta_path.is_file():
        return f"  skip  {scene_dir.name}: no scene.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    result = resolve(scene_dir, meta)
    mask_file = scene_dir / "class_mask.bin"
    if result.mask is not None:
        if not dry_run:
            mask_file.write_bytes(result.mask.astype("uint8").tobytes())
        meta["class_mask_file"] = "class_mask.bin"
    else:
        if not dry_run and mask_file.is_file():
            mask_file.unlink()
        meta["class_mask_file"] = None
    meta["land_cover"] = result.to_dict()
    if not dry_run:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if result.mask is None:
        return f"  none  {scene_dir.name}: {result.reason[:88]}"
    share = {n: float((result.mask == i + 1).mean())
             for i, n in enumerate(CLASS_NAMES)}
    return (f"  {result.source:12s} {scene_dir.name}: "
            f"building {100*share['building']:.1f}%  tree {100*share['tree']:.1f}%  "
            f"water {100*share['water']:.1f}%")


def main() -> int:
    """Segment every scene under the working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="demo_data")
    parser.add_argument("--scene", action="append")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.work_dir) / "scenes"
    if not root.is_dir():
        print(f"No scenes directory at {root}", file=sys.stderr)
        return 1
    names = args.scene or sorted(d.name for d in root.iterdir() if d.is_dir())
    for name in names:
        print(apply(root / name, dry_run=args.dry_run), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
