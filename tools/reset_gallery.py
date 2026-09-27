#!/usr/bin/env python3
"""Reset the platform's scene gallery to the curated demo set.

Every live upload leaves a scene behind, and after a few rehearsal runs the
gallery on the landing page is mostly test files. This removes the generated
ones and leaves the curated scenes alone.

    # see what would go, change nothing
    python tools/reset_gallery.py --work-dir demo_data --dry-run

    # remove every generated scene and its upload
    python tools/reset_gallery.py --work-dir demo_data

    # after regenerating the demo set: stamp scenes as curated so they survive
    python tools/reset_gallery.py --work-dir demo_data --mark 01-new-york-best ...

A scene is curated when its ``scene.json`` carries ``"curated": true``. Nothing
else is consulted -- not the directory name, not the date -- so a scene is kept
only because someone deliberately marked it.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

__all__ = ["main"]


def _is_curated(scene_dir: Path) -> bool:
    """Return whether a scene directory is marked as curated.

    Args:
        scene_dir: Directory holding ``scene.json``.

    Returns:
        ``True`` when its metadata says ``curated``. An unreadable scene.json
        counts as curated: refusing to delete what cannot be read is the safe
        way round.
    """
    meta = scene_dir / "scene.json"
    try:
        return bool(json.loads(meta.read_text(encoding="utf-8")).get("curated"))
    except (OSError, ValueError):
        print(f"  ! {scene_dir.name}: scene.json unreadable — keeping it")
        return True


def _write_index(scenes_root: Path) -> int:
    """Rewrite ``index.json`` from what is on disk, curated scenes first.

    Args:
        scenes_root: The platform's scenes directory.

    Returns:
        How many scenes were listed.
    """
    entries = []
    for candidate in sorted(scenes_root.iterdir()):
        meta = candidate / "scene.json"
        if not meta.is_file():
            continue
        data = json.loads(meta.read_text(encoding="utf-8"))
        entries.append({
            "dir": candidate.name,
            "name": data.get("name", candidate.name),
            "units": data.get("units"),
            "width": data.get("width"),
            "height": data.get("height"),
            "curated": bool(data.get("curated")),
        })
    entries.sort(key=lambda e: (not e["curated"], e["dir"]))
    (scenes_root / "index.json").write_text(
        json.dumps({"scenes": entries}, indent=2) + "\n", encoding="utf-8")
    return len(entries)


def main(argv: list[str] | None = None) -> int:
    """Remove generated scenes, or mark scenes as curated.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit code.
    """
    parser = argparse.ArgumentParser(prog="reset_gallery.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="demo_data",
                        help="The server's --work-dir (default: demo_data).")
    parser.add_argument("--dry-run", action="store_true",
                        help="List what would be removed and stop.")
    parser.add_argument("--mark", nargs="+", metavar="DIR", default=None,
                        help="Mark these scene directories as curated instead "
                             "of deleting anything.")
    args = parser.parse_args(argv)

    root = Path(args.work_dir).expanduser()
    scenes_root = root / "scenes"
    if not scenes_root.is_dir():
        print(f"No scenes directory under {root} — nothing to do.")
        return 1

    if args.mark:
        for name in args.mark:
            meta = scenes_root / name / "scene.json"
            if not meta.is_file():
                print(f"  ! {name}: no scene.json — skipped")
                continue
            data = json.loads(meta.read_text(encoding="utf-8"))
            data["curated"] = True
            meta.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(f"  curated  {name}")
        print(f"{_write_index(scenes_root)} scenes listed.")
        return 0

    removed = 0
    for scene_dir in sorted(scenes_root.iterdir()):
        if not scene_dir.is_dir() or not (scene_dir / "scene.json").is_file():
            continue
        if _is_curated(scene_dir):
            print(f"  keep     {scene_dir.name}")
            continue
        upload_dir = root / "uploads" / scene_dir.name
        print(f"  {'would remove' if args.dry_run else 'removed'} {scene_dir.name}"
              f"{' + its upload' if upload_dir.is_dir() else ''}")
        if not args.dry_run:
            shutil.rmtree(scene_dir, ignore_errors=True)
            shutil.rmtree(upload_dir, ignore_errors=True)
        removed += 1

    if args.dry_run:
        print(f"\nDry run: {removed} scene(s) would be removed. "
              "Re-run without --dry-run to do it.")
        return 0
    print(f"\n{removed} scene(s) removed. {_write_index(scenes_root)} scenes listed.")
    print("Reload the platform page to see the reset gallery.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
