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
| 10 | Viewer tab → picker → **02 · Zermatt**, then **05 · Washington DC** | Zermatt: GLO-30-anchored, 25 km, 821 m relief, opens at 1.5× with the "not true scale" note on screen — drag to 1.0× if asked, 4 m ceiling shown. DC: no georeferencing, so no metres — shape real, values unitless, and the viewer refuses to call them metres. |

**Switch scenes with the picker inside the viewer, not by opening tabs.**

The 12.06 m at step 4 is apron → terminal roof. In raster cells that is
`(col 700, row 980)` at 0.831 m and `(col 531, row 36)` at 12.891 m; the
difference is what the panel prints. Recorded so the figure can be re-checked
against `height.bin` without having to reproduce two clicks by eye.

At step 5 the terrain sits in the bottom quarter of the frame and the rest is
empty — you are 100 m up looking level. It fills in as you descend at step 6.
That is the shot; don't linger on the entry frame.

---

## 2a · The flythrough — one click, and it is off the numbered path

**Play flythrough**, in the viewer panel under *Navigation*, flies a cinematic
path over whatever scene is open: wide and high, down towards the subject, a
slow orbit, then up and back. About 36 s. **Stop** or **Esc** ends it early and
puts your camera back exactly where it was.

Use it when a judge asks to *see* the scene rather than drive it, or at step 2
in place of the orbit drag if the room is large and dragging reads badly.
Nothing else on the click path changes, and the measuring tools are disarmed
while it plays, so it cannot leave a stray measurement on screen.

**What to say:** *"The path is derived from the scene, not hand-animated — it
goes to the largest building cluster when the segmentation mask found one, and
to the greatest local relief otherwise, and the camera is held above the
surface everywhere."* The panel names which of the two it picked for this
scene, and the minimum clearance it is holding.

| Scene | What it flies to |
|-------|------------------|
| 01 New York — best case | largest building cluster (model mask) |
| 04 New York — validated | largest building cluster (model mask) |
| 02 Zermatt, 03 Madrid | greatest local relief (no mask at 10 m/px) |
| 05 Washington DC | largest building cluster (model mask), unitless scene |

**If it is cancelled it is cancelled.** Switching scene mid-flight stops it
cleanly; so does Esc. There is no state left behind to clear.

---

## 2b · Recording the submission video

**Record video**, below the two flythrough buttons, flies the same path and
saves it. Default **1920×1080, 30 fps, 36 s**, about 33 MB of VP9 in a `.webm`,
named `depthwizard-<scene>-<date>.webm`.

1. Open the scene you want. Set the exaggeration and the wall toggle first —
   the clip records what is on screen when you press the button.
2. Press **Record video** and leave the tab alone for ~40 s. The panel says
   *"Recording… the video follows the same path."*
3. The browser offers the file when the path finishes.

**It is frame-stepped, not screen-captured.** The flight is advanced by one
frame at a time, and the next frame is not rendered until the last one has
been acknowledged as captured — a clone of the capture track read through
`MediaStreamTrackProcessor` yields exactly one frame per request, so the loop
waits on a real signal rather than on a clock. A render that misses its slot
therefore lengthens the recording instead of costing a frame. The canvas is
resized to 1080p for the duration and put back afterwards, so the window size
does not matter.

**Verified on 2026-10-12:** three consecutive Zermatt recordings at defaults,
and one of scene 01, each **exactly 1081 frames over 35.99 s** — 36 s × 30 fps
+ 1 — and one more Zermatt run under twelve CPU-burning processes (load 18.8),
also exact, in 36.3 s of wall clock. Before this, the same scene produced 941,
1065 and 1019 frames on three runs.

**The one case that still loses frames** is when the machine cannot render at
the requested rate at all. Asking for 60 fps on Zermatt, where it manages
about 28, the loop stretched 10 s of path into 21.3 s and every frame was
captured, but the encoder wrote 582 of 601: MediaRecorder reports no
backpressure and stamps frames with the clock, so neither the shortfall nor
the stretched duration can be prevented from the page. **The panel says so**
when the loop overruns its budget, and the fix is to record at a lower fps or
a lower mesh resolution. Guaranteeing exactness in that case needs WebCodecs
with explicit timestamps and a vendored WebM muxer, which is a much larger
change than this is worth.

**The panels are burned into the frame**, bottom left: scene, units, height
range, exaggeration, and the same accuracy and land-cover wording the viewer
shows. A recorded clip travels without the app around it, so it has to carry
its own caveats. Every line is read out of the live page, so it cannot say
anything the viewer does not.

**Cancelling discards.** Stop or Esc mid-recording saves nothing and says so.

**With the expected-error overlay on** (§2c), the legend is burned into the
top-right of every frame along with the caption, so a clip that shows a tint
also shows what the colours mean.

**Other sizes:** from the browser console, e.g. a 40 s 720p cut at 24 fps:

```js
__record({ seconds: 40, width: 1280, height: 720, fps: 24 })
```

**MP4, if a judge needs one** — optional, nothing in the project requires
ffmpeg and nothing installs it. If it is already on the machine:

```bash
ffmpeg -i depthwizard-01-new-york-best-2026-10-10.webm \
       -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p out.mp4
```

Measured on this machine: the 36 s 1080p WebM is 33.0 MB; the MP4 is 22.2 MB.

---

## 2c · Expected error — *on request, like the pipeline view*

**Show expected error**, in the viewer panel, tints the terrain by how wrong
this pipeline typically is on each kind of surface, and lists the figures in
metres. Off by default; turning it off restores the view exactly.

**Available on 01 and 04 only**, and the control says why everywhere else
rather than disappearing:

| Scene | What the control says |
|-------|-----------------------|
| 01, 04 New York | available — NYC figures, from other tiles in that city |
| 02 Zermatt, 03 Madrid | no land-cover mask: 10 m/px is below the segmentation model's 2.5 m/px working resolution |
| 05 Washington DC | relative depth, so there is no metric error to show |

**What to say:** *"Trees are the worst class by a wide margin — 8.46 m typical
error against 3.11 m on buildings — and the canopy reads low by 3.8 m on
average, because a depth model sees the top of a tree and the LiDAR reference
measured through it. The tint is that number, per class, on the real surface."*

**What these numbers are, and the two things to say before a judge asks:**

- They are **typical error (RMSE) per land-cover class**, measured by
  `tools/measure_class_error.py` running Stage 1 → Tier C → the validation
  harness over **1,075 of the 1,076 tiles in the frozen val split** — the same
  split, masking rule and 100,000-pixel coverage floor as PROJECT_CONTEXT §4.3,
  which it agrees with to within 1.63 m on every class.
  They are **not a per-pixel confidence and not a confidence interval**, and
  nothing in the UI prints a "±".
- They were measured on **DC, NYC, PHL at 0.33 m/px**. On any other region the
  panel says the figures are borrowed and unvalidated there.

**A class with too little validated coverage is left untinted** and reads "not
enough validation data" — on this split no class fell below it, so every class
carries a figure.

**Measure a height while it is on** and the panel adds the land cover at that
point, that class's typical error and its signed bias. The height itself is
unchanged: this is context for the number, not a correction to it.

**Regenerating the figures** (needs the checkpoint; downloads the split from
the public GAMUS dataset in batches and deletes each batch, so it needs
bandwidth but not 10 GB of free disk; about 45 minutes):

```bash
HF_HUB_OFFLINE=1 ./.venv/bin/python tools/measure_class_error.py \
    --fetch-split val
```

It rewrites `src/stage3_render/data/class_error.json`, which is the only copy
the viewer reads. Nothing in the viewer hardcodes a city, a dataset or a
figure.

---

## 2d · The sun control — lighting only, and it says so

**Lighting is cosmetic.** Moving the sun changes nothing measured: not a
height, not a slope, not the expected-error overlay, not the downloadable
DSM. The panel says so beside the control, and shadow direction is not
evidence about the surface it falls on.

**The control differs by scene, because what can honestly be offered differs.**

| Scene | What you get | Why |
|-------|--------------|-----|
| 02 Zermatt, 03 Madrid | **Date** picker and a **time-of-day** slider in local solar time | The scene records coordinates, so a real sun can be computed for a real date |
| 01, 04 New York, 05 Washington DC | **Azimuth** and **elevation** sliders, labelled illustrative | No coordinates, so no date and no clock exist to show — and none is invented |

**Local solar time, not a timezone.** Noon is when the sun crosses that
scene's own meridian. A civil timezone would be a guess about jurisdictions
and daylight saving that the scene file does not record; longitude is in the
scene, so local solar time is derived rather than assumed.

**The slider spans that place and date's daylight only.** On Zermatt, 21 June
runs 04:20–19:44 and 21 December runs 07:50–16:06; change the date and the
time clamps into the new day rather than putting the sun under the horizon.
Polar day and polar night are handled and named, though no scene on hand is
far enough north to show it.

**What to say:** *"This is the real sun over those coordinates at that date and
time. It makes the terrain readable — raking light is what shows relief — and
it makes the surface no more accurate than it was."*

**Reset** returns to the sun the scene opens with. Untouched, every scene
renders the frame it has always rendered: checked by hashing the rendered
canvas against a build from before the control existed, identical on all five.

**In a recording:** the burned-in caption describes the sun exactly as the
panel does, so a clip of an unreferenced scene carries azimuth and elevation
and **no time or date**, and a clip of Zermatt carries its date and local
solar time.

**One honest limit worth volunteering:** at a very low sun a scene goes dark,
because that is what a low sun does. The exposure slider above is the remedy;
it is not an error state.

---

## 2e · The pipeline view — *on request, not in the ten steps*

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

## 2f · The slope map — and what it is not

**Show slope**, below the expected-error control, tints the terrain by how
steep the reconstructed surface is, in five classes from 0–5° to above 45°,
with a legend in degrees. **Highlight slopes steeper than X** dims everything
gentler than the slider's angle; at 30° on scene 01 the apron returns to its
photograph and only building and aircraft edges stay coloured, which is the
most useful view of it.

**Say the caveat before anyone asks for a number.** It is on screen beside the
legend and burned into any recording:

> Slope comes from estimated heights whose own error is several metres and is
> not spread evenly over a scene, and **it has not been checked against a
> surveyed slope**. Treat it as a reading of the surface this pipeline
> produced, not as a measurement of the ground.

**Slope accuracy is unmeasured.** There is no validated slope figure anywhere
in this project, and nothing on screen offers one. If asked how accurate it
is, the answer is that we have not measured it, and the reason is that the
GAMUS reference is an nDSM we score heights against, not a slope product.

| Scene | What the control does |
|-------|-----------------------|
| 01, 04 New York, 02 Zermatt, 03 Madrid | available — metric heights and a known cell size |
| 05 Washington DC | refused in words: relative depth has no angle, because only the horizontal leg is in metres |

**Measure a height while it is on** and the panel adds the slope and the
percent grade at that point, and which way it faces: a **compass direction**
on a scene with a north-up CRS (Zermatt reads "faces north-west (297°)"), and
a direction **against the picture** on one without ("toward image top-left"),
never a bearing the scene cannot support.

**Two things worth volunteering about the numbers:**

- Slope is computed over **3 m of ground**, not over a pixel: a depth model's
  edges ramp over about 1.3 m, so a per-pixel slope would be mostly noise. The
  scale is in metres so a 0.33 m/px tile and a 10 m/px scene are treated the
  same way.
- **Zermatt reads gentle** — nothing above 30°, three quarters of it under 5° —
  on a mountain whose real slopes are far steeper. That is not a bug in the
  slope map; it is Stage 1's surface being much smoother than the mountain,
  the same thing §4.9 reports as a correlation of 0.24. The slope map is an
  honest picture of what the pipeline produced.

**The slope map and the expected-error overlay are mutually exclusive** —
turning one on turns the other off. With both off the scene is pixel for pixel
what it was.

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
| Flythrough, start to finish | 36 s | — |
| Recording a 36 s clip | 36 s, then the file is offered immediately | 90 s |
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
| 02 Zermatt | **1.5×** | 821 m / 25 km | 821 m of relief across 25 km is subtle at true scale; the note says it is not true scale. |
| 03 Madrid | **8.0×** | 61 m / 25 km | A flat slab at true scale. |
| 04 New York — validated | **2.5×** | 7 m / 338 m | |
| 05 Washington DC | 1.0× | unitless | No setting is "true scale", and the panel says so. |

---

## 8 · Known limitations, in one place

Every line here is already recorded somewhere in this project's reports; this
is the list to answer from, rather than improvising. Volunteering these is
cheaper than being caught by them.

- **Tree canopy is the worst class everywhere** — 8.97 m RMSE in DC against
  5.50 m on buildings — because a bare winter canopy shows ground through the
  branches while the LiDAR reference still records the crown. (§4.3, §9)
- **DC water is the one class the method does not beat its baseline on**:
  8.55 m against an oracle constant's 8.42 m, on the smallest reported class
  in the table. Water really is flat, and a constant is hard to beat on it.
  (§4.3)
- **Slope accuracy is unmeasured.** No slope figure in this project has been
  checked against a surveyed slope, and on a scene whose heights correlate
  weakly with their reference the slope map understates relief — Zermatt
  records 0.24 and reads gentle on alpine terrain. (§2f)
- **Land-cover segmentation only runs below 2.5 m/px.** Building IoU falls
  from 0.77 to 0.023 by 10 m/px, where a building spans one to three pixels;
  above the guard the viewer says so instead of guessing. (§5.4)
- **The expected-error and slope overlays need a metric scene**, and the
  expected-error overlay needs a land-cover mask as well. A relative scene has
  no metres to report and says so rather than hiding the control. (§2c, §2f)
- **Recording is Chromium-only.** It uses `captureStream` and `MediaRecorder`;
  another browser gets a plain message instead of a broken button, and no
  other browser has been tested. (§2b)
- **Hilly terrain has never been validated against LiDAR.** Every measured
  accuracy figure in this project comes from three flat-to-rolling US cities;
  the alpine and Madrid scenes are DEM-anchored and carry a ceiling, not a
  measured residual. (§4.3, §4.6)
- **Polar day and night are unit-tested only.** No scene on hand is far enough
  north for the sun control's polar branches to have been seen on screen.
  (§2d)
- **A DEM-anchored scene's accuracy ceiling is the DEM's specification, not an
  achieved accuracy.** On every scene measured, the binding constraint was
  Stage 1's correlation instead. (§4.8)
- **Correlation on the alpine scene may be albedo, not geometry.** A plain
  grey channel scores +0.2173 against the same DEM where the depth map scores
  +0.2380. (§4.9)

---
