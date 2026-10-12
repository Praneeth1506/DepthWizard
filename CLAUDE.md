# Single-View RGB to 3D Elevation (SIH 2026, ISRO/SAC)

Converts a single-view RGB remote sensing image into an elevation map, then
renders it as a navigable 3D scene. Full background/rationale lives in
`docs/PROJECT_CONTEXT.md` — read it on demand when you need the "why", not
every session. This file is the "what's true right now" summary.

## Pipeline (3 stages, sequential dependency)

```
INPUT (PNG/JPG or GeoTIFF)  [+ optional reference heights]
  -> Stage 1: Relative Depth Extraction (Depth Anything V2)
  -> Stage 2: Scale Calibration — TWO gates, in this order:
       1. Reference heights supplied?  YES -> GCP anchoring, absolute metres.
                                              CRS is NOT consulted.
       2. Georeferenced (valid CRS)?   YES -> DEM anchoring (GLO-30 / SRTM),
                                              absolute metres, capped at the
                                              DEM's own vertical accuracy.
                                       NO  -> relative surface (rDSM), unitless.
  -> Stage 3: 3D Reconstruction & Visualization
```

**The georeferencing check is the SECOND gate, not the only one.** This was
documented wrongly until 2026-09-27. `GCPCalibrator.calibrate()` takes
`(relative_depth, truth_height, eligible, stem)` and never inspects a CRS;
only `SRTMCalibrator` raises `NotGeoreferencedError`. So **a non-georeferenced
image with supplied reference heights already gets absolute metric height
today** — that is the path every GAMUS number in §4.2 came from, and GAMUS
carries no georeferencing at all. Never write or repeat "absolute output
requires a CRS". Live logic: `src/webapp/runner.py::PipelineRunner._calibrate`;
pinned by `tests/test_stage2_glo30.py::TestReferenceHeightsAreNotGatedByCRS`.

All three outcomes converge at Stage 3 — the renderer only needs a heightmap
grid, relative or absolute.

## Current status

- [x] Stage 1: Depth Anything V2 (Large) wired up — DONE (CLI, tiling +
      feathered stitching, GeoTIFF passthrough, metadata sidecar, tests)
- [x] Tile alignment rebuilt as a global offset-only solve (2026-09-25) and
      validated on four real georeferenced scenes. **Re-checked 2026-09-27 on
      the detrended metric** after §4.9 showed raw whole-scene correlation can
      be inflated by a manufactured ramp: alignment survives that stricter
      test (mean detrended |r| 0.221 on against 0.132 off across five scenes)
      and **stays on by default**. See §4.7, §4.7.1 and §4.9.
- [x] Validation harness (`src/validation/`) — RMSE/MAE/correlation,
      per-class and per-city, masking rules, frozen splits, constant
      baseline. Verified against synthetic known-answer cases only.
- [x] GAMUS converter (`tools/gamus_convert.py`) — HDF5 -> PNG + float32
      nDSM + uint8 labels, with a provenance MANIFEST.
- [x] Stage 2 Tier C **GCP anchoring** (`src/stage2_calibration/`) — built and
      measured on the **whole frozen val split** (1,075 of 1,076 tiles,
      2026-10-11): beats an oracle constant-height baseline fitted on the same
      pixels in all three cities — DC 9.08→**6.50**,
      NYC 7.46→**5.65**, PHL 3.30→**2.58** RMSE m —
      and in 17 of 18 city-class pairs, the exception being DC water
      (8.55 vs 8.42). Earlier 45-tile figures are superseded. See
      `docs/PROJECT_CONTEXT.md` §4.3.
- [x] Stage 3 platform (`src/webapp/`) — FastAPI upload -> Stage 1 -> Stage 2
      -> scene, progress reporting, embedded viewer, and height validation
      reusing the harness. `python run_webapp.py`. NOT yet: deployment
      packaging.
- [x] DSM download (2026-09-24) — `GET /api/scenes/{id}/dsm.tif` and a control
      in the results view (`src/webapp/dsm_export.py`). Georeferenced uploads
      keep their CRS and transform (recorded in `scene.json` under
      `georeferencing`); uploads with none produce a valid TIFF that states
      **no CRS** rather than inventing one. Units are in the filename, the band
      description and the TIFF tags.
- [x] Stage 3 first-person navigation — verified working in a real browser
      (pointer lock is refused by headless ones, and by any window that is not
      the frontmost one). Camera is bounded so it cannot go under the terrain
      or fly out of sight; Esc is stated on screen while the pointer is
      captured. Entering fly mode **levels the camera** — pitch to zero, yaw
      kept — so you face the horizon instead of inheriting the orbit camera's
      downward tilt (2026-09-24). A click in fly mode always re-acquires the
      pointer, whether or not a measuring tool is armed; it used to measure
      instead, which froze the scene with no visible way out.
- [x] Demo hardening (2026-09-24) — per-tile progress through Stage 1,
      `--warm-model` to pay the ~13 s checkpoint load at start-up instead of
      during the first upload, server paths stripped from user-facing errors,
      uploaded scenes listed apart from the curated five (plus
      `tools/reset_gallery.py`), and per-scene opening exaggeration. Run sheet:
      `docs/DEMO_RUNSHEET.md`.
- [x] Stage 2 Tier C **DEM anchoring** (`src/stage2_calibration/srtm.py`,
      `dem.py`) — pluggable DEM source, cached to disk, reprojected onto the
      image grid, then delegated to the GCP fitter. **Default source is
      Copernicus GLO-30** (2026-09-27, AWS Open Data, no credential, <4 m LE90,
      itself a DSM); **SRTM 1-arcsec via Skadi is the retained fallback**
      (~16 m, bare terrain). Wired into the platform. NOT testable on GAMUS
      (no CRS). Measured on five real Sentinel-2 scenes: it runs end to end
      everywhere and beats the constant baseline on three of five, but only by
      the margin the correlation guarantees arithmetically. Swapping SRTM for
      GLO-30 changes Zermatt's answer by 2 cm in 505 m — the bottleneck is
      Stage 1, not the DEM. See `docs/PROJECT_CONTEXT.md` §4.6 and §4.8.
- [ ] Stage 2 Tier B (IM2ELEVATION): not started
- [ ] Stage 2 Tier A (RDAH-Net): not started
- [x] Pipeline view (2026-09-24) — `GET /pipeline?scene=<id>` shows the four
      steps as images with their real value ranges, a colour scale bar, which
      of the three calibration paths ran, and that scene's accuracy or the
      explicit absence of one (`src/webapp/stage_view.py`,
      `static/pipeline.*`). Purely additive: reached from a second link on each
      gallery card and from a **collapsed** panel under the result view, so the
      ten-step demo path is untouched. Prepared scenes carry pre-built
      artifacts in `scenes/<id>/stages/`, regenerated by
      `tools/build_stage_previews.py`; a live upload's Stage 1 image is
      recovered from its own job directory, so the runner needed no change.
- [x] Stage 3 auto-flythrough + video export (2026-10-10) — **Play flythrough**
      flies a path derived from the scene (largest building cluster where a
      class mask exists, greatest local relief otherwise): open wide and high,
      descend, slow orbit, rise and pull back, ~36 s. Path planning is a pure
      module with no Three.js or DOM (`src/stage3_render/js/flythrough.js`, 34
      unit tests). **The camera cannot clip into terrain**: control points are
      lifted until the final smoothed curve clears the exaggerated surface
      everywhere, with an unconditional uniform-lift finisher because local
      lifting is not guaranteed to converge — verified on all five curated
      scenes at three exaggerations, sampling 20,000 points per curve.
      **Record video** flies the same path frame-stepped (`captureStream(0)` +
      `requestFrame()`) to a 1080p/30fps WebM, ~33 MB for 36 s; duration,
      resolution and fps are overridable via `__record({...})`. Each frame is
      **gated on a capture acknowledgement** -- a clone of the track read
      through `MediaStreamTrackProcessor` yields one frame per request -- so a
      slow render lengthens the recording instead of dropping a frame; pacing
      to a wall-clock deadline instead produced 941, 1065 and 1019 frames
      against 1081 on the 2500 px scene (2026-10-11). Verified 2026-10-12:
      four runs exactly 1081 frames at 35.99 s, including one under load 18.8.
      **Frames are still lost when the machine cannot render at the requested
      rate at all** (60 fps on Zermatt: 601 captured, 582 encoded, clip
      stretched to 21 s) -- MediaRecorder exposes no backpressure and stamps
      frames with the clock, the panel warns when the loop overruns, and
      fixing it would need WebCodecs plus a vendored muxer. The capture
      goes through a compositing canvas so the **honesty panels are burned into
      every frame** — they are DOM, so a raw canvas capture would have dropped
      them from the one artefact most likely to be watched without the app
      around it. Caption text is read from the live page, never authored in the
      recorder. Measurement clicks and pointer lock are disabled while playing;
      Esc or Stop restores the previous camera exactly; a scene switch cancels
      cleanly; a cancelled recording saves nothing. No network dependency.
      Run sheet: `docs/DEMO_RUNSHEET.md` §2a–2b.
- [x] Stage 3 slope map + aspect on measurement (2026-10-11) — **Show slope**
      tints the terrain by slope class (0–5, 5–15, 15–30, 30–45, above 45°) on
      a warm sequential ramp, with a threshold slider that dims everything
      gentler than the chosen angle; measuring a point also prints slope,
      percent grade and aspect. Pure module (`js/slope.js`, 18 tests) that
      **reuses measure.js's own `localGradient`**, so the colour painted on a
      pixel and the angle printed for it are the same computation — asserted
      by test. Smoothing (3 m) and the gradient half-span (3 m) are expressed
      **in metres on the ground**, not pixels, so resolution does not change
      the answer; the smoothing works on a copy and never on the stored
      heights, and slope is computed from the grid, never from exaggerated or
      extruded geometry. Refusals are first-class: a relative scene has no
      angle, a scene with no ground sample distance has no horizontal leg, and
      a rectangular cell is refused rather than painted wrong along one axis.
      Aspect is a **compass direction only where the scene records a north-up
      CRS**, otherwise named against the picture. **Slope accuracy is
      unmeasured** — there is no validated slope figure in this project, the
      panel says so, and the sentence is burned into any recording. The
      overlay is off by default, mutually exclusive with the expected-error
      overlay, and with both off all five curated scenes hash byte for byte to
      the pre-feature baseline. Run sheet: `docs/DEMO_RUNSHEET.md` §2f.
- [x] Stage 3 sun-position control (2026-10-11) — scrub the sun and watch the
      lighting and shadows move. A scene that records coordinates gets a date
      picker and a time-of-day slider in **local solar time** derived from its
      longitude (never an invented timezone), clamped to that place and date's
      daylight so the sun cannot go below the horizon; a scene with none gets
      azimuth and elevation sliders labelled **illustrative, with no date and
      no clock anywhere**, including in a recorded caption. Solar geometry is
      a pure module (`js/sunpath.js`, no Three.js or DOM) held to **astral's
      own answers** by test: same place and instant, azimuth within 0.05° and
      elevation within 0.2° for every georeferenced scene on disk. Polar day
      and polar night are named, not special-cased, though no scene on hand
      reaches them. Shadow bias scales as 1/sin(elevation) **below 20°** —
      below every scene's own default sun — so an untouched scene renders
      pixel for pixel as it did before the control existed, verified by
      hashing the canvas against a pre-feature build served from a separate
      worktree. Fog eases toward each horizon sample rather than snapping.
      Measured: 61 fps while dragging, median per-frame luminance change 0.18
      of 255 at midday, zero direction reversals across a whole day. Lighting
      is cosmetic and says so: it changes no height, slope, overlay or export,
      and a flythrough holds it still. Run sheet: `docs/DEMO_RUNSHEET.md` §2d.
- [x] Stage 3 expected-error overlay + measurement context (2026-10-10,
      re-measured 2026-10-11) — **Show expected error** tints the terrain by
      each land-cover class's measured typical error (RMSE), with a legend in
      metres; measuring a height also names the class under the point and
      gives that class's typical error and **signed bias** (canopy reads low
      by 3.78 m in NYC). Every number and every qualifying sentence is read
      from `src/stage3_render/data/class_error.json`, which
      `tools/measure_class_error.py` writes by running Stage 1 → Tier C GCP →
      the validation harness; **nothing is typed into viewer code** and tests
      grep both `uncertainty.js` and `viewer.js` for city names and for every
      figure the overlay can print. Measured over **1,075 of the 1,076 tiles
      in the frozen val split** (`--fetch-split val`, which streams the
      dataset in batches so the run needs bandwidth rather than 10 GB of
      disk; 48 min). It agrees with §4.3 — DC 7.18→6.50, NYC 5.57→5.65, PHL
      2.62→2.58 overall, no class further than 1.63 m — and three classes
      §4.3 had to withhold are now reportable. One tile (NYC_32474) is
      recorded as not converted: its labels use 255, outside the known GAMUS
      set. A class below the harness's 100,000-pixel floor reads "not enough
      validation data" and is left untinted; on this split every class clears
      it. The figures are **typical error, not a per-pixel confidence and not
      a confidence interval** — no "±" anywhere. Unavailable states say why
      instead of vanishing: relative scenes have no metric error, and scenes
      coarser than 2.5 m/px have no mask. Overlay is off by default and off
      restores the view pixel for pixel (checked); it is a second mesh
      sharing the terrain geometry, so heights, exports and measurements are
      untouched. Run sheet: `docs/DEMO_RUNSHEET.md` §2c.
- [x] Stage 3 measurement tools — structural height (base→top) and slope
      (two-point + local gradient), in degrees and % grade. Exaggeration-
      invariant, unitless-safe on relative scenes, refuses no-data. Slope
      requires `pixel_size_m` in the scene payload and is disabled without it.
- [x] Stage 3 renderer (`src/stage3_render/`) — heightmap-displaced mesh,
      photo texture, orbit + first-person nav, adjustable vertical
      exaggeration, configurable mesh resolution and invalid-pixel policy.
      Texture alignment verified quantitatively; 60 FPS at all resolutions
      on an M4. Mesh horizontal spacing is in metres only when the scene is
      metric AND carries `pixel_size_m`, so "1.0x" is true scale there;
      relative scenes keep vertex-unit spacing, because pairing a metric
      horizontal axis with a unitless vertical one has no true scale to
      honour and renders as a pancake. NOT yet: deployment packaging.

Update this checklist as stages complete. This is the single source of
truth for "what exists" — don't infer status from file presence alone.

## Stage-specific rules

**Stage 1 (Depth Anything V2):**
- Model: `depth-anything/Depth-Anything-V2-Large-hf`, checkpoint size is a
  config param (default Large; Small for fast local iteration).
- Output is unitless relative depth. Never let downstream code or docs
  imply these values are metric.
- Tiling required above a configurable max resolution (default 1024x1024),
  overlap default 128px, feathered blend on stitch — not simple averaging.
- **Tile alignment is one additive offset per tile and NO scale**, solved
  globally over all overlaps at once (`solve_tile_offsets`), gauge-fixed by
  sum(offsets) = 0. On by default since 2026-09-25, **re-confirmed
  2026-09-27 against the ramp-immune detrended metric** (§4.9). Do not
  reintroduce a
  fitted scale: a scale is not identifiable from real overlaps (OLS returns
  `r · sd_ref/sd_src`, and real neighbouring predictions agree at |r| well
  under 1 and often negatively), and the version that fitted one was
  measurably worse than no alignment on every scene tested. Do not make the
  solve sequential either — no chain is what removes the drift. Measured
  gains in |r| vs SRTM: Zermatt +26%, Pune +188%, Madrid +58%, Mumbai land
  +16%. See `docs/PROJECT_CONTEXT.md` §4.7.
- Must preserve GeoTIFF CRS/transform through Stage 1 even though it's
  unused there; Stage 2's georeferenced branch needs it.

**Stage 2 (do not start Tier A work without being asked):**
- Three tiers, in build-order priority: C (DEM anchoring, no training) →
  B (IM2ELEVATION, pretrained, immediate baseline) → A (RDAH-Net
  reimplementation, highest ceiling, requires training).
- Tier A repo (`github.com/Elenairene/RDAH-Net`) now has real code +
  pretrained checkpoints (Figshare-linked) as of this project's last check
  — verify this is still true before assuming it, the same author group
  has a history of slow repo population on other projects.
- Validation target is **GAMUS** (organizer-provided, supersedes
  DFC2019-Track1). Train/select on its train/val splits, report on test.
  Three things to keep straight, details in `docs/PROJECT_CONTEXT.md` §5.1:
  its ground truth is **nDSM (height above ground), not DSM** — don't let
  the terms blur; it is **aerial 0.33m orthophoto, not satellite**, so the
  domain gap to ISRO imagery is real; and it carries **no georeferencing**,
  so it exercises the relative branch only. Its semantic labels let us
  stratify RMSE/MAE by land cover, which the rubric asks for.
- Tier C accuracy ceiling is **the reference DEM's own** vertical accuracy —
  <4 m (LE90) for the GLO-30 default, ~16 m for the SRTM fallback. It is read
  off the source, never hardcoded. Never imply sub-metre accuracy from this
  path, and **never present the ceiling as achieved accuracy**: it is the
  DEM's specification, and on every scene measured the binding constraint was
  Stage 1's correlation instead. The UI must keep showing the ceiling, the
  DEM's provenance and its datum beside any DEM-anchored number — and must
  name the DEM that actually ran, since a card reading "SRTM" beside a GLO-30
  number is a provenance error (this happened; see `_dem_label`).
- The ground-vs-surface mismatch is a property of **the source**, not of the
  calibration: SRTM samples *terrain*, Stage 1 depth describes the *surface*
  (roofs, canopy), and they differ by exactly the quantity a DSM is meant to
  report. `prefer_ground` therefore **defaults to the inverse of the source's
  `is_surface_model` flag** — on for SRTM, off for GLO-30, which is itself a
  DSM. Do not restore a constant default: `True` everywhere was measured worse
  on 10 of 10 comparisons across five scenes (§4.8). An explicit bool still
  overrides it. Note the mismatch mostly **does not survive the 30 m posting**
  anyway — the two DEMs agree at r = 0.968–0.9995 — so do not expect the
  surface/terrain distinction to buy accuracy. This path suits km-scale terrain
  relief, not flat urban tiles: a 1024px tile at 0.33m spans ~11 DEM cells,
  which is not enough to fit anything.
- The non-georeferenced branch (rDSM) can only be validated on internal
  ordering consistency, never in absolute/metric terms.

**Stage 3:**
- Engine: Three.js (default choice — deployable as a zip, no install
  friction for judges). Don't switch to Unity/Babylon without being asked.
- First-person navigation **cannot be verified in a headless browser** —
  Chromium refuses pointer lock there ("root document is not valid for
  pointer lock"). Test it headed and with the window focused, or it looks
  broken when it is not.
- Technique: heightmap-displaced mesh, original RGB as texture, free-roam
  camera. **Both** navigation modes ship and are verified: orbit
  (OrbitControls) and first-person (PointerLockControls), switchable without
  reloading the scene. The problem statement names first-person twice, so
  "first-person and/or orbit" is not an acceptable way to describe it.
- **Slope accuracy has never been measured** and must not be presented as
  though it had. It is a height difference over a horizontal distance, so it
  carries both heights' error divided by the baseline — over a short baseline
  that amplifies the error rather than averaging it away. The viewer states
  this while the Slope tool is armed, and the pipeline view states it too. If
  slope is ever validated, both copies come from
  `webapp.stage_view.SLOPE_UNVALIDATED` and its viewer twin.
- The two colourised stage images (Stage 1 depth, Stage 2 heights) are
  **pixel-identical by construction** whenever the fit is non-degenerate: an
  affine rescale cannot change a surface's shape. The value ranges printed
  under them are therefore the only visible evidence that calibration did
  anything, and must never be dropped as decoration.

## Evaluation rubric (keep visible — drives priorities)

50% DSM accuracy (RMSE/MAE/correlation vs LiDAR, broken out by land-cover
type — urban/sparse/hilly/forested, not one aggregate number) + 50%
rendering quality/UX (projection accuracy, navigability, standalone
deployment). Don't let Stage 2 accuracy work crowd out Stage 3 polish or
vice versa — they're graded equally.

## Working-tree rules (learned the hard way, 2026-10-11)

**Never overwrite a working file to compare against history.** `git checkout
<rev> -- <path>` and `git restore`, `reset`, `stash` and `clean` all write into
the working tree, and `<path>` being a directory takes every file in it. Doing
this to compare two renders destroyed an uncommitted implementation of
footprint wall extrusion that had taken a session to write. To look at an older
version, use `git show <rev>:path` for content, or `git worktree add <dir>
<rev>` for a whole tree, both of which leave the working tree alone; to run the
older build, start a second server from that worktree on another port.

**Commit or copy uncommitted work before any operation that touches the tree.**
The recovery above only worked because the edits had been made through scripts
whose text survived in the session transcript, which is luck, not a backup.
Anything worth an hour is worth a commit.

## Known risks to actively guard against

- Forested/vegetated terrain is a documented weak point for every method
  in this pipeline. DFC2019 is mostly urban — don't assume forest
  generalization without testing it.
- Do not claim or imply metric accuracy anywhere the input had no real
  georeferencing.

## Project structure (update as it solidifies)

```
src/
  stage1_depth/      # Depth Anything V2 wiring, tiling/stitching
  validation/        # the scorecard: metrics, masking, splits, baselines
  stage2_calibration/# Tier C: gcp.py (anchor fit), srtm.py + dem.py (SRTM)
  stage3_render/     # Three.js viewer, measurement tools
  webapp/            # FastAPI upload -> pipeline -> scene, embedded viewer,
                     #   dsm_export.py: the downloadable GeoTIFF
                     #   stage_view.py: the four-step "show the pipeline" view
tools/
  gamus_convert.py   # GAMUS HDF5 -> PNG/npy + MANIFEST (needs requirements-tools.txt)
  reset_gallery.py   # drop uploaded scenes; keeps scene.json "curated": true ones
  build_stage_previews.py  # rebuild scenes/<id>/stages/ for the pipeline view
external/            # third-party research code, cloned not vendored, gitignored
configs/
  default.yaml       # Stage 1 config
  eval_splits.json   # FROZEN evaluation splits - do not regenerate casually
tests/
sample_data/         # real GAMUS tiles + MANIFEST
outputs/
docs/
  PROJECT_CONTEXT.md  # full background doc, read on demand
  DEMO_RUNSHEET.md    # live-demo click path, timings and fallbacks
```

**Downloaded rasters (`src/webapp/dsm_export.py`):** the DSM handed to a user
carries its units in the filename, the band description and the TIFF tags — a
float32 raster of metres and one of unitless relative depth are
indistinguishable once downloaded. A scene with no recorded georeferencing
gets **no CRS**, never an assumed one.

**Validation rules (see `src/validation/`):** never report a pooled
cross-city number as a headline — DC/NYC/PHL use three different nDSM
conventions. Never score a relative depth map against metric ground truth;
the harness refuses to. Every metric carries its masking rule. Every real
method must beat the constant-height baseline.

## Commands

```bash
# Environment (Python 3.10+; developed on 3.13.7)
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# Tests
./.venv/bin/python -m pytest -m "not slow"   # fast: no model, no network, ~1s
./.venv/bin/python -m pytest -m slow         # needs the real checkpoint
./.venv/bin/python -m pytest                 # everything

# Platform, warmed and ready for a live demo (see docs/DEMO_RUNSHEET.md)
./.venv/bin/python run_webapp.py --work-dir demo_data --warm-model

# Drop scenes generated by uploads, keeping the curated demo set
./.venv/bin/python tools/reset_gallery.py --work-dir demo_data [--dry-run]

# Rebuild the prepared scenes' stage images (needs the checkpoint, ~40 s).
# Every scene must report r=+1.000000000: that is the check that the depth
# shown is the depth its heights were fitted from, not a lookalike re-run.
HF_HUB_OFFLINE=1 ./.venv/bin/python tools/build_stage_previews.py \
    --work-dir demo_data [--check]

# Stage 1 CLI (single file or a directory for batch mode)
./.venv/bin/python run_stage1.py \
    --input sample_data/scene.tif \
    --output-dir outputs/ \
    --config configs/default.yaml

# Fast local iteration
./.venv/bin/python run_stage1.py --input sample_data/ --output-dir outputs/ \
    --config configs/default.yaml --model-size small --max-tile-size 512
```

Lint (ruff is configured in `pyproject.toml` but deliberately kept out of
`requirements.txt`, since it is not needed to run or test Stage 1):

```bash
pipx run ruff check .
```

## Conventions

- Python 3.10+, PyTorch, `transformers`, `rasterio` for geo I/O. **`pyproj`
  is NOT a dependency** — nothing imports it and it is not installed;
  rasterio's bundled PROJ covers the CRS work. Do not write code that
  assumes it is there.
- Config over hardcoding: model size, tile size, overlap should all be
  CLI/config parameters, not constants buried in code.
- Auto-detect CUDA vs CPU, log which is in use — never hardcode either.
- Keep tiling/stitching logic unit-testable without requiring the actual
  model to run (dummy arrays).