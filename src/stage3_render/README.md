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

## Lighting, sky and fog

`js/environment.js` owns the sun, its shadow map, the Three.js `Sky` shader and
distance fog. It is **entirely cosmetic**: it reads scene bounds and adds lights,
and it touches no height, no measurement and no reported figure.

Three things there are derived rather than fixed, because the scenes span two
orders of magnitude (a 338 m tile against a 25 km alpine scene):

- **The shadow frustum** is fitted to the mesh's bounding sphere *including the
  current vertical exaggeration*, so it is re-fitted whenever the exaggeration
  slider moves. A frustum fitted at 1.0x clips the top off the same scene at
  8.0x. Shadow bias is likewise derived from how much ground one shadow texel
  covers, not from a constant. Measured: shadow radius comes out 239 for the
  airport tile and 17,681 for Zermatt.
- **Fog** uses a fixed *atmospheric* distance for scenes with real units, so the
  25 km scene hazes and the 338 m tile does not. Tying it to scene extent
  instead — the first attempt — made every scene equally hazy at its own scale,
  which is wrong for a small tile: across 338 m of real air you see nothing.
  Relative scenes have no metres to measure haze in, so those fall back to a
  multiple of extent.
- **Exposure** defaults per scene from the texture's own mean luminance. One
  value cannot serve both dark alpine rock and a bright concrete apron; the
  slider still overrides it.

**Sun position** is real for georeferenced scenes: `src/webapp/sun.py` computes
it with `astral` at the scene's own coordinates, at a morning golden hour, and
writes it into `scene.json` under `lighting`. Scenes with no coordinates get a
fixed angle and the panel says so, because there is no answer to give for
imagery that never had a position. A real sun angle makes the picture
plausible, not measured, and the payload says that in as many words.

One deliberate non-change: the texture's `magFilter` stays `NearestFilter`.
Close up that looks blocky, but it is what keeps the photo's pixel grid aligned
with the mesh vertex grid, which is the correspondence `alignment-check.js`
verifies. Anisotropic filtering (already at the device maximum) covers the
oblique-angle case it was actually meant to.

## Building walls (experimental, off by default)

A displaced flat grid has no vertical faces, so a building side renders as a
one-cell ramp with roof texture stretched down it. `buildWallGeometry` in
`js/heightmap.js` replaces qualifying cells with a flat-topped box: a roof
patch at the cell's highest corner and vertical sides down to its lowest.
Faces do not share vertices, so `computeVertexNormals` gives each its true
normal and walls shade correctly under the sun rather than as a soft bevel.
Walls are drawn as a second geometry group with a flat mineral material, which
leaves the terrain's own UVs — and the alignment guarantee resting on them —
untouched.

**Off by default, and the "Building edges" control switches it on.** It is
correct on data with real discontinuities and only partly so on data without;
see below.

Three rules it follows:

- **The threshold reads true heights, never displayed ones.** Vertical
  exaggeration is cosmetic, and the viewer rescales vertices in place without
  rebuilding, so a threshold on displayed heights would make walls pop in and
  out as the slider moved and go stale in between.
- **Rise alone is not enough; rise-over-run decides.** A 2 m rise is a building
  edge on a 0.33 m/px tile and an ordinary slope on a 10 m/px alpine scene. The
  gradient test is what keeps Zermatt from becoming a staircase: measured, it
  walls 1 cell there and 0 on Madrid.
- **Never at a no-data boundary.** A cell with any invalid corner is skipped,
  because walling the edge of missing data presents absence as structure.

### The measured limitation

Depth Anything does not produce sharp edges. On scene 01 the largest height
change between two adjacent pixels **anywhere in the raster is 4.3 m**, against
buildings 12 m tall, and edges ramp over a band 4 px wide at the median and
7 px at p90. There is no discontinuity in that data to detect. Measuring the
rise across a window (`WALL_DEFAULTS.edgeSpan`, sized in metres so it collapses
to nothing on coarse scenes) recovers the full height and turns a band into one
slab, but the surrounding ramp geometry still interpenetrates it and speckles
through the wall face.

So walls are clean on LiDAR-derived heights and on any true step, and partial on
depth-model output. The fix is not a better threshold.

### The segmentation seam

`WALL_DEFAULTS.classMask` and `wallClasses` gate which discontinuities become
walls, and `scene.json` may declare a `class_mask_file` that the loader picks
up. Nothing here produces or interprets classes; a scene without a mask walls
every qualifying edge.

Measured on a labelled GAMUS tile (DC_01_25, 45% tree canopy, real LiDAR nDSM):

| | walled cells | wall triangles |
|---|---|---|
| no mask | 361,278 | 1,128,682 |
| mask, buildings only | 31,313 | 101,658 |

An **11.5x** reduction, and visually the difference between a city and a field
of blocky towers where the trees were. That is the argument for the mask.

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
