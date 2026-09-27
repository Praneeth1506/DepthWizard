#!/usr/bin/env python3
"""Launch the interactive visualization platform.

    python run_webapp.py                 # http://127.0.0.1:8000
    python run_webapp.py --port 9000 --work-dir ./runtime

The platform serves three things: the upload interface at ``/``, the Stage 3
viewer at ``/viewer/``, and the scenes it generates at ``/viewer/scenes/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _warm_model(app: object, model_size: str) -> None:
    """Load a checkpoint in the background so the first upload does not.

    Runs on its own daemon thread: the server must start serving the viewer
    and the prepared scenes immediately, which is what someone reaches for if
    the live path is slow. The model cache is locked, so an upload arriving
    mid-warm waits for this load rather than starting a second one.

    Args:
        app: The built application, carrying ``state.models``.
        model_size: Checkpoint to load.

    Returns:
        None.
    """
    import threading
    import time

    from stage1_depth import Stage1Config

    def warm() -> None:
        """Load the checkpoint and report how long it took."""
        started = time.perf_counter()
        try:
            app.state.models.get(Stage1Config(model_size=model_size))
        except Exception as exc:  # noqa: BLE001 - a failed warm-up is not fatal
            print(f"Warm-up    {model_size} checkpoint did not load: {exc}")
            print("           Uploads will load it on demand instead.")
            return
        print(f"Warm-up    {model_size} checkpoint ready "
              f"({time.perf_counter() - started:.1f} s) — uploads are now fast")

    print(f"Warm-up    loading the {model_size} checkpoint in the background…")
    threading.Thread(target=warm, name="warm-model", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    """Start the server.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        A process exit code.
    """
    parser = argparse.ArgumentParser(prog="run_webapp.py", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--work-dir", default=None,
                        help="Where uploads and generated scenes are kept. "
                             "A temporary directory is used by default; nothing "
                             "survives a restart either way.")
    parser.add_argument("--log-level", default="info",
                        choices=("critical", "error", "warning", "info", "debug"))
    parser.add_argument("--warm-model", nargs="?", const="large", default=None,
                        choices=("small", "base", "large"),
                        help="Load this checkpoint at start-up instead of "
                             "during the first upload. Loading Large costs "
                             "about 13 s, and paying it here rather than in "
                             "front of an audience is the point. The server "
                             "accepts uploads while it warms; they wait for "
                             "it exactly as they would have anyway.")
    args = parser.parse_args(argv)

    import uvicorn

    from webapp.app import create_app

    app = create_app(Path(args.work_dir).expanduser() if args.work_dir else None)
    print(f"Platform   http://{args.host}:{args.port}/")
    print(f"Viewer     http://{args.host}:{args.port}/viewer/")
    print(f"Work dir   {app.state.work_root}")
    if args.warm_model:
        _warm_model(app, args.warm_model)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
