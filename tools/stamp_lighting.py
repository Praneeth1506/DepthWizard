#!/usr/bin/env python3
"""Add or refresh the cosmetic ``lighting`` block in existing scene.json files.

New scenes get this block from ``export_for_viewer.export_scene``. Scenes
exported before lighting existed do not, so this backfills them in place
without re-running the pipeline -- the block is derived entirely from
georeferencing that is already recorded, so nothing is recomputed and no
measured value is touched.

A scene with no georeferencing is skipped and reported as such. That is the
correct outcome, not a failure: there is no sun position for imagery that never
had coordinates, and the viewer falls back to a fixed angle for those.

Usage:
    ./.venv/bin/python tools/stamp_lighting.py --work-dir demo_data [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from webapp.sun import lighting_for_scene  # noqa: E402


def stamp(scene_dir: Path, *, dry_run: bool) -> str:
    """Write the lighting block into one scene's metadata.

    Args:
        scene_dir: Directory holding ``scene.json``.
        dry_run: Report what would change without writing.

    Returns:
        A one-line human-readable outcome.
    """
    meta_path = scene_dir / "scene.json"
    if not meta_path.is_file():
        return f"  skip  {scene_dir.name}: no scene.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    lighting = lighting_for_scene(
        meta.get("georeferencing"), int(meta["width"]), int(meta["height"]))
    if lighting is None:
        # Remove a stale block if the scene lost its georeferencing somehow,
        # so the file never claims a sun position it cannot justify.
        changed = meta.pop("lighting", None) is not None
        if changed and not dry_run:
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return (f"  none  {scene_dir.name}: not georeferenced — the viewer's "
                f"fixed fallback sun applies{' (removed stale block)' if changed else ''}")

    if meta.get("lighting") == lighting:
        return f"  ok    {scene_dir.name}: unchanged"
    meta["lighting"] = lighting
    if not dry_run:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return (f"  {'would' if dry_run else 'set  '} {scene_dir.name}: "
            f"sun az {lighting['sun_azimuth_deg']:.1f}°, "
            f"el {lighting['sun_elevation_deg']:.1f}° "
            f"at {lighting['latitude']:.3f}, {lighting['longitude']:.3f}")


def main() -> int:
    """Stamp every scene under the working directory.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="demo_data",
                        help="Platform working directory holding scenes/.")
    parser.add_argument("--scene", action="append",
                        help="Scene directory name; repeatable. Default: all.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would change without writing.")
    args = parser.parse_args()

    scenes_root = Path(args.work_dir) / "scenes"
    if not scenes_root.is_dir():
        print(f"No scenes directory at {scenes_root}", file=sys.stderr)
        return 1

    names = args.scene or sorted(
        d.name for d in scenes_root.iterdir() if d.is_dir())
    for name in names:
        print(stamp(scenes_root / name, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
