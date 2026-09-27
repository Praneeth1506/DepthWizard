"""Assemble the "show the pipeline" payload for one exported scene.

The three stages already produce everything this module shows; none of it was
reachable from the browser, so a viewer went from an uploaded photograph
straight to a 3-D surface with no sight of the two steps in between. This
module turns what is on disk into an ordered, captioned progression:

1. the RGB input, which is the scene's own ``texture.png``;
2. Stage 1's **relative depth**, unitless, colourised;
3. Stage 2's **calibrated heights**, in metres or explicitly unitless;
4. Stage 3, the existing viewer, embedded unchanged.

Two rules govern everything here.

**Nothing is computed that the pipeline did not already decide.** The units, the
accuracy figure and the calibration path are read out of ``scene.json``, which
Stage 2 wrote. This module chooses wording, never numbers.

**The value ranges are the point.** Steps 2 and 3 are the *same picture*: Stage 2
fits ``height = a x depth + b``, and an affine rescale cannot change the shape of
anything, so the two colourised images are pixel-identical whenever the fit is
non-degenerate. What calibration changes is the axis, from an arbitrary range
with no unit to a range of metres. Printing both ranges under the images is
therefore not decoration; without it the calibration stage looks like it did
nothing at all.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from stage1_depth.colormaps import COLORMAPS, apply_colormap, normalize_for_display

__all__ = [
    "StageViewError",
    "build_stage_view",
    "calibration_path_of",
    "ensure_stage_previews",
    "ramp_stops",
    "SLOPE_UNVALIDATED",
    "STAGES_DIRNAME",
]


class StageViewError(Exception):
    """A scene could not be described as a pipeline progression."""


#: Subdirectory of a scene that holds the per-stage artifacts this module
#: serves. It sits inside the scene directory so the existing static mount at
#: ``/viewer/scenes`` serves it with no new file-serving route, and so
#: ``tools/reset_gallery.py`` removes it along with the scene it belongs to.
STAGES_DIRNAME = "stages"

#: Where the value ranges of the two generated images are cached, inside the
#: stages directory. Deliberately *not* ``scene.json``: the runner amends that
#: file from the worker thread after an export, and a request handler writing
#: it at the same moment could lose the accuracy figure. A sidecar cannot race
#: anything, and losing it costs only the recomputation it saves.
STAGES_SIDECAR = "stages.json"

#: Colour ramp for both the Stage 1 and the Stage 2 image. Deliberately the
#: same ramp for both: they are the same picture, and giving them different
#: ramps would manufacture a visual difference where the real difference is in
#: the numbers underneath.
STAGE_COLORMAP = "viridis"

#: What a slope measurement may be claimed to mean. Slope accuracy has never
#: been measured against reference data. It is derived from a difference of two
#: heights over a horizontal distance, so it inherits the height error and
#: divides it by that distance -- over a short baseline that amplifies it.
#: Stated rather than omitted, in the same way the rest of the interface states
#: what it does not know.
SLOPE_UNVALIDATED = (
    "Slope accuracy is unvalidated: it has never been measured against "
    "reference data. A slope is a difference of two heights over a horizontal "
    "distance, so it carries both heights' error and divides it by that "
    "distance — over a short baseline that makes the error larger, not smaller."
)


def _read_scene(scene_dir: Path) -> dict[str, Any]:
    """Read and lightly validate a scene's metadata.

    Args:
        scene_dir: Directory holding ``scene.json``.

    Returns:
        The parsed metadata.

    Raises:
        StageViewError: If it is missing or unreadable.
    """
    path = scene_dir / "scene.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageViewError(f"{scene_dir.name} has no readable scene.json") from exc
    if not isinstance(meta, dict) or "width" not in meta or "height" not in meta:
        raise StageViewError(f"{scene_dir.name}/scene.json is not a scene payload")
    return meta


def _read_heights(scene_dir: Path, meta: dict[str, Any]) -> np.ndarray:
    """Load a scene's height grid from the same file the viewer draws.

    Args:
        scene_dir: The scene directory.
        meta: Its parsed ``scene.json``.

    Returns:
        Float32 heights of shape ``(height, width)``, NaN where masked.

    Raises:
        StageViewError: If ``height.bin`` is missing or the wrong size.
    """
    path = scene_dir / meta.get("height_file", "height.bin")
    try:
        flat = np.fromfile(path, dtype="<f4")
    except OSError as exc:
        raise StageViewError(f"{scene_dir.name} has no readable height grid") from exc
    expected = int(meta["width"]) * int(meta["height"])
    if flat.size != expected:
        raise StageViewError(
            f"{scene_dir.name}: height grid is {flat.size} values, expected "
            f"{expected}")
    return flat.reshape(int(meta["height"]), int(meta["width"]))


def _finite_range(values: np.ndarray) -> tuple[float, float] | None:
    """Return ``(min, max)`` over finite values, or ``None`` if there are none.

    Args:
        values: Any float array.

    Returns:
        The range, or ``None`` when every value is NaN or infinite.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.min()), float(finite.max())


def ramp_stops(name: str = STAGE_COLORMAP, count: int = 17) -> list[str]:
    """Sample a colormap into hex stops for a CSS gradient.

    The scale bar beside each image has to be the *same* ramp the PNG was drawn
    with, or it is a lie about what the colours mean. Sampling the one lookup
    table both of them use is what guarantees that.

    Args:
        name: Colormap name, as :mod:`stage1_depth.colormaps` knows it.
        count: Number of stops to emit.

    Returns:
        Hex colour strings, low value first.
    """
    table = COLORMAPS[name]
    indices = np.linspace(0, 255, count).round().astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in table[indices]]


def _colourise(values: np.ndarray, destination: Path) -> dict[str, float] | None:
    """Write a colourised PNG of a value grid, normalised over its finite range.

    Args:
        values: Float grid to draw.
        destination: PNG path to write.

    Returns:
        ``{"low": ..., "high": ...}`` — the range mapped onto the ramp — or
        ``None`` if the grid held no finite values.

    Raises:
        StageViewError: If the file cannot be written.
    """
    span = _finite_range(values)
    if span is None:
        return None
    normalized, low, high = normalize_for_display(values)
    rgb = apply_colormap(normalized, STAGE_COLORMAP)
    # Masked pixels are absent, not low. Drawn through the ramp they take the
    # ramp's darkest colour, which reads as "deep" rather than "no data" -- the
    # same mistake the exporter avoids by storing them as NaN in the first
    # place. They are painted a flat neutral grey instead.
    holes = ~np.isfinite(values)
    if holes.any():
        rgb = rgb.copy()
        rgb[holes] = (64, 68, 74)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Written aside and moved into place. Two browsers can ask for the same
    # uncached scene at the same moment, and a reader that arrives midway
    # through a direct write is served half a PNG -- which renders as a
    # truncated image, not as an error anyone would notice.
    staging = destination.with_name(f".{destination.name}.partial")
    try:
        Image.fromarray(rgb, mode="RGB").save(staging, format="PNG", optimize=True)
        staging.replace(destination)
    except (OSError, ValueError) as exc:
        staging.unlink(missing_ok=True)
        raise StageViewError(f"Could not write {destination.name}: {exc}") from exc
    return {"low": low, "high": high}


def _stage1_from_job(uploads_root: Path | None, scene_id: str) -> Path | None:
    """Find the Stage 1 depth array an upload left in its own working directory.

    An uploaded scene's directory name is its job id, and the runner keeps that
    job's Stage 1 artifacts under ``uploads/<job id>/stage1``. Reading them back
    is what lets a live upload show its Stage 1 step without the runner having
    to write anything extra, so the upload path is untouched.

    Args:
        uploads_root: The platform's uploads directory, or ``None``.
        scene_id: Scene directory name, which for an upload is its job id.

    Returns:
        The depth ``.npy``, or ``None`` if this scene did not come from an
        upload made by this server.
    """
    if uploads_root is None:
        return None
    stage1 = uploads_root / scene_id / "stage1"
    if not stage1.is_dir():
        return None
    candidates = sorted(stage1.glob("*_depth.npy"))
    return candidates[0] if candidates else None


def ensure_stage_previews(
    scene_dir: Path, uploads_root: Path | None = None, force: bool = False,
) -> dict[str, Any]:
    """Make sure a scene's per-stage images exist, building what is missing.

    Stage 2's image is always derivable: it is the scene's own height grid,
    which is on disk by definition. Stage 1's is derivable only when the raw
    depth array survived -- either pre-built by ``tools/build_stage_previews.py``
    or left behind by the job that produced the scene. When neither is true the
    step reports itself unavailable rather than showing a substitute, because
    the only honest substitute for a Stage 1 depth map is the Stage 2 image,
    and presenting that as Stage 1 would erase the distinction this whole view
    exists to draw.

    Args:
        scene_dir: The scene directory.
        uploads_root: Where job working directories live, if any.
        force: Rebuild images that already exist.

    Returns:
        ``{"stage1": {...} | None, "stage2": {...}}`` describing each image.

    Raises:
        StageViewError: If the scene cannot be read.
    """
    meta = _read_scene(scene_dir)
    stages = scene_dir / STAGES_DIRNAME
    sidecar = stages / STAGES_SIDECAR
    recorded: dict[str, Any] = {}
    if not force and sidecar.is_file():
        try:
            recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = {}

    stage2_png = stages / "stage2_height.png"
    stage2 = recorded.get("stage2")
    rebuilt = False
    if force or not stage2_png.is_file() or not stage2:
        stage2 = _colourise(_read_heights(scene_dir, meta), stage2_png)
        rebuilt = True

    stage1 = recorded.get("stage1")
    stage1_png = stages / "stage1_depth.png"
    if force or not stage1_png.is_file() or not stage1:
        depth_npy = stages / "stage1_depth.npy"
        if not depth_npy.is_file():
            found = _stage1_from_job(uploads_root, scene_dir.name)
            depth_npy = found if found is not None else depth_npy
        if depth_npy.is_file():
            try:
                depth = np.load(depth_npy)
            except (OSError, ValueError) as exc:
                raise StageViewError(
                    f"{scene_dir.name}: Stage 1 depth could not be read: {exc}"
                ) from exc
            stage1 = _colourise(np.asarray(depth, dtype=np.float32), stage1_png)
        else:
            stage1 = None
        rebuilt = True

    built = {"stage1": stage1, "stage2": stage2}
    if rebuilt:
        # Best effort. A scene directory that cannot be written still renders;
        # it just recomputes its ranges on the next request.
        try:
            stages.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(
                json.dumps({**built,
                            "generated_utc": datetime.now(timezone.utc).isoformat(),
                            "colormap": STAGE_COLORMAP}, indent=2) + "\n",
                encoding="utf-8")
        except OSError:
            pass
    return built


def calibration_path_of(meta: dict[str, Any]) -> str:
    """Decide which Stage 2 route produced this scene.

    Derived rather than stored, so that scenes exported before this view
    existed describe themselves correctly. An explicit ``calibration.path`` in
    the metadata wins when one is present.

    The derivation is exact, not a guess:

    * unitless output can only be the uncalibrated branch;
    * an accuracy figure sourced from a *ceiling* can only be the DEM branch,
      since that is the only path with an a-priori ceiling instead of a measured
      residual, and one sourced from supplied reference heights can only be the
      control-point branch;
    * with neither figure recorded, georeferencing is the branch point the
      pipeline itself uses.

    Args:
        meta: A parsed ``scene.json``.

    Returns:
        ``"gcp"``, ``"srtm"`` or ``"none"``.
    """
    explicit = (meta.get("calibration") or {}).get("path")
    if explicit in {"gcp", "srtm", "none"}:
        return explicit
    if meta.get("units") != "metres":
        return "none"
    source = ((meta.get("accuracy_context") or {}).get("source") or "").lower()
    if "ceiling" in source:
        return "srtm"
    if "reference" in source:
        return "gcp"
    return "srtm" if meta.get("georeferencing") else "gcp"


#: Plain-language description of each Stage 2 route, for a reader who has never
#: heard of a ground control point. Keyed by the value
#: :func:`calibration_path_of` returns.
_CALIBRATION_COPY: dict[str, dict[str, str]] = {
    "gcp": {
        "label": "Anchored on known reference heights",
        "summary": (
            "Real measured heights were supplied for this scene. Stage 2 sampled "
            "control points from them and fitted the one straight-line relation "
            "that turns the depth map's arbitrary numbers into metres. Those "
            "control-point pixels are then excluded from the accuracy figure, so "
            "the fit is never marked against the data that chose it."
        ),
        "output": "Height above local ground, in metres.",
    },
    "srtm": {
        "label": "Anchored on satellite elevation (coarse DEM)",
        "summary": (
            "No reference heights were supplied, but the image carries a "
            "coordinate system, so Stage 2 fetched a public 30 m elevation model "
            "for the same ground and fitted the depth map against it. No "
            "account, key or local data was needed."
        ),
        "output": "Absolute elevation above the DEM's datum, in metres.",
    },
    "none": {
        "label": "No calibration was possible — relative output only",
        "summary": (
            "No reference heights were supplied and the image carries no "
            "coordinate system, so there was nothing to fix the scale against. "
            "Stage 2 had no input it could act on and passed Stage 1's surface "
            "through unchanged."
        ),
        "output": (
            "A relative surface. Its shape is meaningful; its values are "
            "unitless and are NOT metres."
        ),
    },
}


def _calibration_block(meta: dict[str, Any]) -> dict[str, Any]:
    """Describe the Stage 2 route this scene took, in plain language.

    Args:
        meta: A parsed ``scene.json``.

    Returns:
        The calibration card's payload.
    """
    path = calibration_path_of(meta)
    stored = meta.get("calibration") or {}
    copy = _CALIBRATION_COPY[path]
    return {
        "path": path,
        "label": stored.get("label") or copy["label"],
        "summary": stored.get("summary") or copy["summary"],
        "output": stored.get("output") or copy["output"],
        # Scene-specific honesty that no general rule produces -- for instance
        # that the SRTM fit did not beat a constant-height baseline on a
        # particular scene. Written into scene.json for the curated scenes by
        # tools/build_stage_previews.py, absent otherwise.
        "caveats": list(stored.get("caveats") or ()),
    }


def _accuracy_block(meta: dict[str, Any]) -> dict[str, Any]:
    """State this scene's measured error, or say plainly that there is none.

    Three kinds of answer, which must not be allowed to read alike: a residual
    measured against reference data, an a-priori ceiling that was never checked
    against anything, and no figure at all.

    Args:
        meta: A parsed ``scene.json``.

    Returns:
        The accuracy card's payload.
    """
    context = meta.get("accuracy_context") or {}
    rmse = context.get("rmse")
    if rmse is None:
        return {
            "kind": "none",
            "value": None,
            "headline": "No accuracy figure for this scene",
            "detail": (
                "No reference heights were supplied, so there is nothing to "
                "compare against. This is a blank, not a zero: the error is "
                "unknown, and a relative surface could not be scored in metres "
                "even if it were."
            ),
        }
    ceiling = "ceiling" in (context.get("source") or "").lower()
    if ceiling:
        # Name the DEM that actually ran. The source string carries it; falling
        # back to a bare "the reference DEM" is better than naming the wrong
        # product, which is what a hardcoded "SRTM" did once the source became
        # pluggable.
        label = (context.get("source") or "").split(" vertical accuracy")[0].strip()
        named = label or "the reference DEM"
        return {
            "kind": "ceiling",
            "value": float(rmse),
            "headline": f"Accuracy ceiling: {float(rmse):g} m — not a measured result",
            "detail": (
                f"Scale was fitted against {named}, whose own vertical accuracy "
                f"is about {float(rmse):g} m. Nothing derived from it can be "
                "better than that, however small the fit residual looks. No "
                "reference heights were supplied for this scene, so the fit was "
                "never checked against independent data."
            ),
        }
    return {
        "kind": "measured",
        "value": float(rmse),
        "headline": f"RMSE {float(rmse):.2f} m against reference heights",
        "detail": (
            "Measured by the same validation harness the command line uses, "
            "averaged over every scored pixel of the scene, with the "
            "control-point pixels excluded. It is a whole-scene average, not a "
            "tolerance for any single measurement: individual points may be "
            "considerably better or worse."
        ),
    }


def _fmt(value: float) -> str:
    """Format a value for a range label, keeping small numbers legible.

    Args:
        value: The number to render.

    Returns:
        A short decimal string.
    """
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _range_block(span: dict[str, float] | None, units_label: str,
                 quantity: str, units_short: str | None = None,
                 ) -> dict[str, Any] | None:
    """Build the labelled value range printed under one stage image.

    Args:
        span: ``{"low": ..., "high": ...}`` or ``None``.
        units_label: What one unit of this quantity is, e.g. ``"m"``. This is
            the loud form, which on a relative scene says outright that the
            values are not metres.
        quantity: The name of the quantity, e.g. ``"relative depth"``.
        units_short: The bare unit for the scale bar, where the loud form does
            not fit between the two end values. Defaults to ``units_label``.

    Returns:
        The range payload, or ``None`` when there was no finite data.
    """
    if span is None:
        return None
    low, high = span["low"], span["high"]
    return {
        "low": low,
        "high": high,
        "units_label": units_label,
        "units_short": units_short or units_label,
        "quantity": quantity,
        "text": f"{quantity}: {_fmt(low)} to {_fmt(high)}, {units_label}",
        "stops": ramp_stops(),
    }


def build_stage_view(
    scene_dir: Path, uploads_root: Path | None = None,
    scene_url_base: str = "/viewer/scenes",
) -> dict[str, Any]:
    """Describe one scene as the four-step pipeline that produced it.

    Args:
        scene_dir: The scene directory.
        uploads_root: Where job working directories live, used to recover a
            live upload's Stage 1 depth. ``None`` skips that lookup.
        scene_url_base: URL prefix the scene's files are served under.

    Returns:
        The payload the pipeline page renders.

    Raises:
        StageViewError: If the scene cannot be read.
    """
    meta = _read_scene(scene_dir)
    images = ensure_stage_previews(scene_dir, uploads_root)
    scene_id = scene_dir.name
    base = f"{scene_url_base}/{scene_id}"
    metric = meta.get("units") == "metres"
    units_label = meta.get("units_label") or ("m" if metric else "relative")
    calibration = _calibration_block(meta)
    accuracy = _accuracy_block(meta)

    stage2_quantity = "height" if metric else "relative depth"
    stage2_units = units_label if metric else "unitless — NOT metres"

    steps: list[dict[str, Any]] = [
        {
            "key": "input",
            "number": 1,
            "title": "Input — one ordinary photograph",
            "stage": "Input",
            "image": f"{base}/{meta.get('texture_file', 'texture.png')}",
            "caption": (
                "A single overhead RGB image, "
                f"{meta['width']} × {meta['height']} pixels. This is everything "
                "the pipeline is given: one viewpoint, no stereo pair, no laser "
                "scan, no second pass. Every height further down is inferred "
                "from this picture alone."
            ),
            "range": None,
            "unavailable": None,
        },
        {
            "key": "stage1",
            "number": 2,
            "title": "Stage 1 — relative depth",
            "stage": "Depth Anything V2",
            "image": f"{base}/{STAGES_DIRNAME}/stage1_depth.png"
                     if images["stage1"] else None,
            "caption": (
                "A depth model read the photograph and estimated, for every "
                "pixel, how near it is to the camera — brighter is nearer, and "
                "for an overhead view nearer means higher. These numbers are "
                "<b>unitless</b>. They say only what is higher than what; they "
                "do not say by how much, and they are not comparable between "
                "two images."
            ),
            "range": _range_block(images["stage1"], "unitless", "relative depth"),
            "unavailable": None if images["stage1"] else (
                "This scene's raw Stage 1 depth array is not on disk, so its "
                "image cannot be drawn. Rebuild it with "
                "tools/build_stage_previews.py."
            ),
        },
        {
            "key": "stage2",
            "number": 3,
            "title": (
                "Stage 2 — calibrated heights" if metric
                else "Stage 2 — no calibration was possible"
            ),
            "stage": calibration["label"],
            "image": f"{base}/{STAGES_DIRNAME}/stage2_height.png"
                     if images["stage2"] else None,
            "caption": (
                (
                    "Stage 2 fitted the depth map's arbitrary numbers onto a real "
                    "scale, so every pixel now carries a height <b>in metres</b>. "
                    "The picture is deliberately the same: fitting a scale and an "
                    "offset cannot change the shape of a surface. What changed is "
                    "the axis underneath it — read the two ranges."
                ) if metric else (
                    "Nothing could be fitted for this scene, so Stage 1's surface "
                    "passed through unchanged. The values are still "
                    "<b>unitless</b>. The shape is real; the numbers are not "
                    "metres and the interface will not label them as such."
                )
            ),
            "range": _range_block(images["stage2"], stage2_units, stage2_quantity,
                                  units_short=units_label if metric else "unitless"),
            "unavailable": None if images["stage2"] else (
                "This scene's height grid holds no finite values."
            ),
        },
        {
            "key": "stage3",
            "number": 4,
            "title": "Stage 3 — the navigable surface",
            "stage": "Three.js viewer",
            "image": None,
            "viewer_url": f"/viewer/?scene={scene_id}",
            "caption": (
                "The height grid from step 3 displaces a mesh, and the original "
                "photograph from step 1 is drawn over it as the texture. That is "
                "the whole of the 3-D view: nothing is added, and nothing that is "
                "not in the two pictures above is visible in it."
            ),
            "range": None,
            "unavailable": None,
        },
    ]

    return {
        "scene_id": scene_id,
        "name": meta.get("name") or scene_id,
        "width": int(meta["width"]),
        "height": int(meta["height"]),
        "units": meta.get("units"),
        "units_label": units_label,
        "is_metric": bool(metric),
        "pixel_size_m": meta.get("pixel_size_m"),
        "curated": bool(meta.get("curated")),
        "viewer_url": f"/viewer/?scene={scene_id}",
        "steps": steps,
        "calibration": calibration,
        "accuracy": accuracy,
        "slope_note": SLOPE_UNVALIDATED,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
