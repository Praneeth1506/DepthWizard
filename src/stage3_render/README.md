# Stage 3 — Terrain Viewer

Renders a height map as a navigable, photo-textured 3D scene. This is the
renderer only: no upload interface, no backend, no deployment packaging.

## Run it

```bash
# 1. Export a scene from an existing Tier C output (already done for the
#    scenes in scenes/ — skip if you just want to look)
python tools/export_for_viewer.py \
    --height <tierc_heights>.npy --units metres \
    --texture <tile>.png \
    --invalid-from <ground_truth_ndsm>.npy \
    --output src/stage3_render/scenes/<name> --index

# 2. Serve the directory (file:// will not work — ES modules need HTTP)
python -m http.server 8000 --directory src/stage3_render

# 3. Open it
open http://localhost:8000/
```

Pick a scene from the dropdown, or deep-link one:
`http://localhost:8000/?scene=DC_43_50`.

## Tests

```bash
node --test src/stage3_render/test/*.test.js
```

24 tests over the heightmap-to-mesh conversion: UV alignment, ramp and block
geometry, exaggeration, and each invalid-pixel policy. No browser required.

## What it does and does not assume

The viewer takes **a grid of heights plus a texture**. It does not know about
GAMUS, Stage 1 or Stage 2, and it does not know whether the heights are metres
or unitless relative depth — the unit label travels in `scene.json` and is
displayed verbatim. A relative scene shows an explicit "unitless, no real-world
scale" warning, because the demo must never imply metric accuracy for imagery
that never had it.

That is what keeps this usable for the large georeferenced scene later: the
renderer's interface is the same either way.

## Controls

| | Orbit | First-person |
|---|---|---|
| Look | drag | move mouse (click to capture) |
| Move | scroll to zoom, right-drag to pan | `W` `A` `S` `D`, `Space`/`Shift` for up/down, hold `Ctrl` to go faster |
| Exit | — | `Esc` |

`R` resets the view, `F` toggles first-person. The control list is on screen by
default rather than hidden behind a help button.

## Invalid pixels

Masked fill (the GAMUS DC `-5.000` value) is stored as `NaN` by the exporter
and defaults to being rendered as a **hole** — triangles touching invalid data
are dropped. It is a deliberate choice over the alternatives:

- **hole** (default): unambiguous. You can see that data is missing.
- **flat**: closes the surface at a stated level. Tidier, but invents a
  surface that is not measured.
- **interpolate**: fills from neighbours. Best-looking, most misleading.

What must never happen is rendering `-5.000` as a height, which draws a
five-metre pit that reads as a real quarry.
