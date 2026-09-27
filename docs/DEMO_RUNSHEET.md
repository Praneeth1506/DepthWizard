# Demo run sheet

Keep this open on your phone. Measured against the build of 2026-09-27.

---

## 1 · Start

```bash
cd ~/Desktop/DepthWizard
HF_HUB_OFFLINE=1 ./.venv/bin/python run_webapp.py --work-dir demo_data --warm-model
```

Wait for **both** lines, then open `http://127.0.0.1:8000/`:

```
Platform   http://127.0.0.1:8000/
Warm-up    large checkpoint ready (3.1 s) — uploads are now fast
```

You should see **five** prepared scenes and nothing else.

**`address already in use`** — a server from a rehearsal is still running. Stop it
and start again:

```bash
pkill -f "run_webapp.py --work-dir demo_data"
```

**Gallery cluttered** — `./.venv/bin/python tools/reset_gallery.py --work-dir demo_data`
(never touches the five curated scenes).

**"See the pipeline" shows a Stage 1 step with no image** — that scene's depth
array is missing. Rebuild the prepared set, which takes about 40 s and needs the
checkpoint:

```bash
HF_HUB_OFFLINE=1 ./.venv/bin/python tools/build_stage_previews.py --work-dir demo_data
```

Every scene must print `ok` with `r=+1.000000000`. That correlation is the check
that the depth on screen is the depth those heights were actually fitted from,
not a fresh run that happens to look similar. A `WARN` means do not show that
scene's pipeline view. `--check` verifies without rebuilding.

**Before you press F:** click once on the 3-D scene, and make sure the browser
window is the frontmost window on screen. Pointer lock is refused to a window
that is not frontmost, and when it is refused the scene just sits there looking
broken. See §5.

---

## 2 · The click path

| # | Do | Say |
|---|----|-----|
| 1 | Landing page | Upload, view, validate — the three things asked for. |
| 2 | Open **01 · New York — best case** | One RGB photo → navigable 3-D terrain. Photo texture on a displaced mesh. |
| 3 | Drag to orbit | Free-roam navigation, 60 FPS. |
| 4 | **Height** → click the apron, then the terminal roof | **12.06 m**. Panel states whole-scene RMSE 1.52 m, and that it is not a per-point tolerance. |
| 5 | **Measure → Off**, then press **F** | First-person. The view levels to the horizon automatically. |
| 6 | Hold **Shift ~3 s**, then **W** to walk | Standing on the apron looking up at the terminal. Panel says "Flying — press Esc to release the mouse". **Esc** returns the cursor, **R** resets, **F** returns to orbit. |
| 7 | Platform tab → drop `sample_data/PHL_0496.png` → **Reconstruct terrain** | The live path: upload → Depth Anything V2 → scene, ~2.5 s. |
| 8 | Read the result panel | Relative, not metres — no reference heights were supplied, and the UI says so rather than inventing units. |
| 9 | **Download relative surface (TIFF) ↓** | float32, opens in QGIS, labelled *relative (unitless) · no CRS*. A GeoTIFF input gives metres with the source CRS instead. |
| 10 | Viewer tab → picker → **02 · Zermatt**, then **05 · Washington DC** | Zermatt: GLO-30-anchored, 25 km, 821 m relief, true 1.0× scale, 4 m ceiling shown. DC: no georeferencing, so no metres — shape real, values unitless, and the viewer refuses to call them metres. |

**Switch scenes with the picker inside the viewer, not by opening tabs.**

The 12.06 m at step 4 is apron → terminal roof. In raster cells that is
`(col 700, row 980)` at 0.831 m and `(col 531, row 36)` at 12.891 m; the
difference is what the panel prints. Recorded so the figure can be re-checked
against `height.bin` without having to reproduce two clicks by eye.

At step 5 the terrain sits in the bottom quarter of the frame and the rest is
empty — you are 100 m up looking level. It fills in as you descend at step 6.
That is the shot; don't linger on the entry frame.

---

## 2b · The pipeline view — *on request, not in the ten steps*

**This is deliberately off the click path.** It is what you open when a judge
asks *how* the surface was arrived at, or when you want to show the two stages
between the photograph and the terrain. Nothing above changes if you never open
it.

**Two ways in, both one click:**

| From | Where |
|------|-------|
| A prepared scene | Landing page → under any gallery card, **"See the pipeline →"** (opens a new tab) |
| A live upload | Result panel, below the 3-D view → **"See the pipeline"** (collapsed; click to expand) |

You can also type it: `http://127.0.0.1:8000/pipeline?scene=02-zermatt-alps`.

**What is on it:** four numbered steps — the input photograph, Stage 1's
relative depth colourised, Stage 2's calibrated heights colourised, and the 3-D
view. Under each image is the **actual value range** it covers, with a colour
scale bar. Hanging off step 3: which calibration path ran, in plain language,
and the accuracy figure for that scene.

**The line to say, and it is the whole point of the view:**

> Steps 2 and 3 are the same picture. They have to be — calibration fits a
> scale and an offset, and that cannot change the shape of a surface. Look at
> the numbers underneath instead. That is what the calibration stage bought.

Then read the two ranges aloud. On **01 · New York** they are *relative depth
53.9 to 319.5, unitless* and *height −1.69 to 16.5 m*.

**Per scene, what it will say — these differ on purpose, so pick to suit the
question:**

| Scene | Path it names | Accuracy it states |
|-------|---------------|--------------------|
| 01 New York — best case | Anchored on known reference heights | **RMSE 1.52 m**, measured, green |
| 02 Zermatt | Anchored on satellite elevation (coarse DEM) | **4 m ceiling — "not a measured result"**, amber, plus four caveats |
| 03 Madrid | Anchored on satellite elevation (coarse DEM) | 4 m ceiling, amber |
| 04 New York — validated | Anchored on known reference heights | **RMSE 3.79 m**, measured, green |
| 05 Washington DC | **No calibration was possible** | "No accuracy figure for this scene" |

**Scene 02 says out loud what its number is worth.** Its caveats read
*"calibrated RMSE 505.5 m against an oracle constant-height baseline of
519.7 m — it edges past the baseline, but only by the margin a correlation of
+0.24 guarantees arithmetically"*, then that **the 4 m ceiling is the DEM's
published accuracy, not this scene's achieved accuracy**, then that a plain grey
channel of the same image scores +0.2173 against the same DEM so much of the
agreement may be albedo rather than geometry. **Do not skip past them, and do
not apologise for them.** Say it first and it is a project that measures its own
methods and reports what the numbers do not support; let a judge find it and it
is a claim you were caught on. It is also the cleanest way to explain why Tier B
and Tier A are the roadmap.

**If asked why 4 m and not SRTM's 16 m:** the DEM source was swapped to
Copernicus GLO-30 on 2026-09-27 because it is better specified and free of
credentials. Be ready with the honest half of that: **it changed this scene's
answer by 2 cm in 505 m.** At a 30 m posting the two DEMs agree at r = 0.9995,
so the ceiling improved and the result did not. The bottleneck is Stage 1.

**Scene 05 opens with an amber banner** saying steps 2 and 3 are the same image
with the same numbers *and that this is the finding, not a fault*. That is the
scene to open if someone doubts the interface would admit to a gap.

**Slope** now carries a note wherever it is offered: the viewer's measurement
panel, while the Slope tool is armed, and on this page. It says slope accuracy
is unvalidated and explains why it is worse than the height error rather than
better — the error of two heights divided by a short baseline. That note sits
*beside* the scene's height accuracy, not instead of it.

**Timing (measured):** the five prepared scenes are pre-built, so their page
answers in **2 ms**. A live upload's images are built on its first request —
**0.27 s** at 1024 px — and cached from then on. A 2500 px scene costs 2.9 s to
build, which is why the prepared set is baked ahead of time and not left to the
first judge who clicks it.

---

## 3 · Timings (so you know what "stuck" looks like)

Four cold runs, this machine, real GPU. Spread between runs was under 100 ms
everywhere except the upload.

| Step | Expect | Worry after |
|------|--------|-------------|
| Server answering | ~1 s | 10 s |
| Checkpoint warm-up (background) | 3.0–3.2 s | 60 s |
| Platform page + gallery | 0.1 s | 5 s |
| Prepared scene, 1024 px (01, 04, 05) | 0.2 s | 10 s |
| Prepared scene, 2500 px (02, 03) | 0.3 s | 15 s |
| **Live upload, 1024 px, warm** | **2.4–2.8 s** | 15 s |
| First upload without `--warm-model` | 5.4 s — 3 s of it labelled "Loading the … checkpoint — once per server start" | 30 s |
| Live upload, 2048 px | 8.9 s, bar counts "tile *n* of 9" throughout | 30 s |
| DSM download | 0.1 s, 2.3 MB | 5 s |
| Pipeline view, prepared scene | 0.002 s (pre-built) | 5 s |
| Pipeline view, first open of an upload | 0.27 s at 1024 px | 10 s |
| Shift from entry height to ground | ~3 s of held Shift | — |

**Stripes moving = alive.** A multi-tile run also counts tiles.

---

## 4 · If the live upload fails

1. Don't retry twice. Say *"that's the live path; here's the same pipeline on a
   prepared scene"* and move on.
2. Picker → **04 · New York — validated against LiDAR (RMSE 3.79 m)**. Same
   pipeline, and it carries the accuracy figures the rubric asks about.
3. If the *page* is wrong rather than the upload, reload it. A running job is
   picked up at the right step; a finished one appears under "Generated on this
   server".
4. If the server is gone, re-run the start command. The five scenes are on disk.

---

## 5 · Do not do these live

- **Don't press F with the browser window not frontmost.** Pointer lock is
  refused, the scene freezes, and it looks broken when it is not. Click the
  scene once; if the panel still says "Click the scene to start flying", click
  it again — that does now re-acquire the mouse.
- **Don't open a scene per tab.** Use the picker. Tabs accumulate 3-D contexts.
- **Don't upload a second image while one is processing** unless you mean to —
  it queues, and the panel says "waiting — 1 job ahead".
- **Don't drag a file outside the dashed drop zone.** It is caught, but the zone
  flashes amber and that is a second you don't need.
- **Don't fly on Zermatt without short taps.** Movement scales with the scene:
  you cross 25 km in about five seconds, which is disorienting on a projector.
- **Don't promise metres on scene 05.** It is relative depth. Say so first and it
  becomes a design decision instead of a gap.
- **Don't claim sub-metre accuracy from the DEM path (scenes 02, 03).** The
  ceiling is 4 m and the UI says so. Contradicting your own screen is the worst
  outcome in the room.
- **Don't quote the 4 m ceiling as this project's accuracy.** It is Copernicus
  GLO-30's published specification, not a measured result on these scenes, and
  the card says "not a measured result" right beside it.

**Looks broken, isn't:** at ground level on city scenes (01, 04, 05) building
walls smear into vertical streaks. A heightmap has roofs and ground, no
facades — it is 2.5-D by construction. Say it before a judge points at it.

---

## 6 · If asked "can we have the actual DSM?"

The download button on the results view — float32 GeoTIFF of the heights on
screen. **GeoTIFF in** → metres with the source CRS, opens in QGIS on the right
ground. **PNG/JPEG in** → a valid TIFF with **no CRS**, labelled unitless,
because the imagery never had a coordinate system and the file will not invent
one. Say that out loud; it is the point, not an apology. Units are in the
filename, the band description and the TIFF tags.

---

## 7 · Scene defaults, if asked

Vertical scale is always on screen, and anything but 1.0× carries a
"not true scale" note.

| Scene | Opens | Relief | Why |
|-------|-------|--------|-----|
| 01 New York — best case | 1.0× | 18 m / 338 m | Reads at true scale. |
| 02 Zermatt | 1.0× | 821 m / 25 km | True scale is the best view. |
| 03 Madrid | **8.0×** | 61 m / 25 km | A flat slab at true scale. |
| 04 New York — validated | **2.5×** | 7 m / 338 m | |
| 05 Washington DC | 1.0× | unitless | No setting is "true scale", and the panel says so. |
