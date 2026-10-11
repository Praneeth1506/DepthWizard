# Project Context: Single-View RGB to 3D Elevation (SIH 2026, ISRO/SAC)

This document is the persistent project knowledge for an SIH 2026 submission. Read it in full before answering any question about this project. It contains the problem statement, the chosen architecture, model decisions with pretrained/training status, verified resource links, requirements, and open risks. Treat everything below as settled project context unless the user explicitly says a decision has changed.

---

## 1. The Problem Statement (verbatim intent, condensed)

**Organization:** Indian Space Research Organisation (ISRO), Department of Space / SAC
**Category:** Software &nbsp;|&nbsp; **Theme:** Disaster Management &nbsp;|&nbsp; **Event:** Smart India Hackathon 2026
**Contacts:** Hemant Kumar Lalwani (hemant.lalwani@sac.isro.gov.in), Ashutosh Gupta (ashutoshg@sac.isro.gov.in), Jugal Patel (jugal.patel@sac.isro.gov.in)

**Goal:** Build an end-to-end software pipeline that converts a **single-view optical RGB remote-sensing image** into a **high-precision elevation map**, then renders that elevation as an **interactive, navigable 3D scene**.

**Two required input modes:**
- **Non-georeferenced imagery** (PNG/JPG, no coordinate metadata) &rarr; produce a **relative Digital Surface Model (rDSM)**. No absolute units possible; internal consistency only.
- **Georeferenced imagery** (GeoTIFF, has a coordinate reference system) &rarr; produce an **absolute DSM in metric height**, using a coarse DEM (e.g. SRTM 30 m) or sparse Ground Control Points (GCPs) to anchor scale.

**Required pipeline shape (from the problem statement's own milestones):**
1. Elevation Extraction &mdash; pretrained monocular depth model extracts geometric structure from the single RGB image.
2. Scale Calibration &mdash; convert relative depth to absolute height using DEMs/GCPs/semantic priors (georeferenced path only).
3. Visualization Layer &mdash; project the original image onto a generated 3D terrain mesh; render in Unity, Three.js, or Babylon.js; support first-person navigable flythrough.

**Evaluation rubric (50/50 split, memorize this, it drives priorities):**
- **50% &mdash; DSM Estimation accuracy and validation:** RMSE, MAE, correlation vs LiDAR/reference data; stability specifically checked across urban, sparse, hilly, and forested landscapes.
- **50% &mdash; Visualization rendering quality and UX:** projection accuracy, visual fidelity, navigability of the flythrough, interface intuitiveness, software stability, successful standalone deployment.

**Required deliverable:** a unified software suite with full source, technical documentation, an Elevation Estimation Module (accepts PNG/JPG/TIFF, outputs a DSM in a standard geospatial format, i.e. GeoTIFF), and an Interactive Visualization Platform (upload imagery, view reconstructed terrain, validate heights against reference data).

**Dataset guidance from organizers [VERIFIED 2026-09-24, repo read directly]:** the organizer repo is `https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026` (problem statement ID **26175**). It is **not a dataset** &mdash; two commits, a single 4.6 KB `README.md`, no imagery. It names **GAMUS as the recommended dataset**, pointing at the same HuggingFace link we already use, and states that any open-source remote-sensing depth dataset is acceptable *"provided it supports both relative depth training and metric scale calibration"*. SRTM 30 m is suggested as the coarse DEM source. Final evaluation will use genuine ISRO RGB-band optical satellite imagery.

---

## 2. Why This Problem Is Hard (do not let this get lost in implementation detail)

Two compounding technical obstacles shape every design decision below:

1. **Scale ambiguity.** A monocular depth model cannot know absolute size from one image; infinitely many real 3D scenes project to the same 2D image. Foundation depth models output *relative*, unitless depth, not metres.
2. **Orbital-scale compression.** In overhead/satellite imagery specifically, the numeric range of relative depth and the numeric range of true object height (a building is metres tall; the sensor is hundreds of km away) do not correspond proportionally. The RDAH-Net paper (Section 4 below) quantifies this: typical building heights are well under 0.2% of the sensor-to-ground distance for a satellite like Gaofen-7. Naively rescaling a depth map does not work.

There is also a **domain gap**: depth foundation models are trained mostly on street-level/indoor photography, not nadir (straight-down) overhead imagery, so backbone choice must be justified by documented zero-shot generalization to remote sensing, not just general reputation.

**Consequence for architecture:** the pipeline cannot be "run a depth model, done." A dedicated second stage, whose only job is relative-depth-to-absolute-height calibration, is where most of the achievable accuracy is actually won or lost. Do not let effort concentrate on Stage 1 or Stage 3 at Stage 2's expense.

---

## 3. Chosen Architecture: Three-Stage Pipeline

```
INPUT: single RGB image (PNG / JPG / GeoTIFF)  [+ optional reference heights]
  |
  v
STAGE 1  Relative Depth Extraction  -->  dense unitless depth map
  |
  v
STAGE 2  Scale Calibration  -->  TWO gates, in this order:
  |
  |   1. Reference heights supplied?
  |      YES -> Tier C GCP anchoring. Absolute metres.
  |              CRS is NOT consulted and is NOT required.
  |      NO  -> fall through to gate 2.
  |
  |   2. Is the image georeferenced (valid CRS + transform)?
  |      YES -> Tier C DEM anchoring against GLO-30 / SRTM. Absolute metres,
  |              capped at the DEM's own vertical accuracy.
  |      NO  -> normalized relative DSM (rDSM). Unitless, never metres.
  v
STAGE 3  3D Reconstruction & Visualization  -->  textured, navigable mesh
```

**The georeferencing check is the *second* gate, not the only one** &mdash; this
was documented wrongly until 2026-09-27 and the correction matters for what the
system can be said to do. `GCPCalibrator.calibrate()` takes
`(relative_depth, truth_height, eligible, stem)` and never inspects a CRS; only
`SRTMCalibrator` raises `NotGeoreferencedError`. So **a non-georeferenced image
with supplied reference heights already gets absolute metric height today**, and
that is precisely the path that produced every GAMUS number in &sect;4.2 &mdash;
GAMUS carries no georeferencing at all. Any statement that absolute output
requires a CRS is false, and any diagram showing one gate is describing code
that was never written. The live branch logic is
`src/webapp/runner.py::PipelineRunner._calibrate`.

All three outcomes converge again at Stage 3, since the renderer only needs a
heightmap grid; it does not care whether the values are relative or absolute.

---

## 4. Stage-by-Stage Model and Algorithm Decisions

### Stage 1 &mdash; Relative Depth Extraction: SETTLED, use as-is

**Chosen model: Depth Anything V2, ViT-Large encoder.** Pretrained, zero-shot, no training required. This is not a contested choice: it is independently the same backbone chosen by the RDAH-Net paper (Section 5 below) for the same reason we're choosing it, i.e. documented zero-shot generalization to remote-sensing-like imagery without fine-tuning.

- Architecture: DINOv2 vision backbone + DPT (Dense Prediction Transformer) decoding head.
- Trained on ~595K synthetic labeled images + 62M+ real unlabeled images (precise synthetic supervision, distilled from a large teacher into smaller deployable students).
- ~10x faster inference than diffusion-based depth models (e.g. Marigold), sharper edges on thin structures (useful for building outlines).
- Use Small (24.8M params) for fast prototyping; use **Large (335.3M params)** for the final submission's best structural detail. Giant (1.3B) was announced but never actually released; do not plan around it.
- For very large scene tiles exceeding the model's validated input resolution: tile into overlapping patches, run separately, blend/stitch (feathering or averaging).

**Pretrained checkpoints (verified live, Hugging Face, September 2026):**
- Small: `https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf`
- Base: `https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf`
- **Large (use this one): `https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf`**
- Metric-outdoor variant (useful only as a side-by-side sanity check, not a real solution): `https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf`
- Interactive demo: `https://huggingface.co/spaces/depth-anything/Depth-Anything-V2`
- Paper: `https://arxiv.org/abs/2406.09414` (NeurIPS 2024, free on arXiv)
- Official code: `https://github.com/DepthAnything/Depth-Anything-V2`

Minimal usage:
```python
from transformers import pipeline
from PIL import Image

depth_pipe = pipeline(task="depth-estimation",
                       model="depth-anything/Depth-Anything-V2-Large-hf")
image = Image.open("tile.tif").convert("RGB")
result = depth_pipe(image)
relative_depth = result["predicted_depth"]   # unitless, HxW
```

### Stage 2 &mdash; Scale Calibration: THE ACCURACY BOTTLENECK, no single ready-made answer

**Important, do not let this get glossed over:** there is no publicly downloadable pretrained model that performs relative-depth-to-absolute-height calibration for remote sensing at state-of-the-art accuracy. This was checked directly, not assumed. Use the three-tier plan below.

**Tier A &mdash; RDAH-Net. VERIFIED 2026-09-23: working code and loadable pretrained
checkpoints exist. The earlier "must train from scratch" assumption is superseded.**
- Paper: *RDAH-Net: Bridging Relative Depth and Absolute Height for Monocular Height
  Estimation in Remote Sensing*, Jiang, Wang, Jiao, Zhu, Xiang, You. *Remote Sensing*
  2026, 18(7), 1024. `https://www.mdpi.com/2072-4292/18/7/1024`
- Code: `https://github.com/Elenairene/RDAH-Net` (MIT).
  Weights/data: Figshare `https://doi.org/10.6084/m9.figshare.31986864` (MIT, v2,
  published 2026-04-12).

**[VERIFIED &mdash; repo inspected and executed in an isolated venv at `external/rdahnet/`]**
- **Real code, not scaffolding.** `train.py` (754 lines), `test.py` (614),
  `loaddata.py` (137), `nyu_transform.py` (467), plus train/test split lists for
  all three datasets (Track1 2,226/557; Swiss 8,823/2,204; HK 1,179/293).
- **The model is defined inline and duplicated in both `train.py` and `test.py`.**
  There is no separate model module, so the two copies can drift. If we vendor
  anything, vendor one copy deliberately.
- **Backbone is `MobileViT_S_Light`, NOT MobileNetV2.** The paper's abstract (and
  our earlier note here) says "MobileNetV2 enhanced with CBAM"; the code implements
  a lightweight MobileViT-S: `ConvLayer` stem + three `MobileViTBlock` stages with
  block attention. CBAM *is* present, applied to the encoder features. So the
  methods section is right and the abstract is wrong. Cross-modal bidirectional
  attention with positional encoding and the PixelShuffle decoder are all present
  as described.
- **Model instantiates at 5.37M parameters**, matching the paper's claim exactly.
- **Checkpoints download and load.** Three `.pth` files (65.5 MB each). Two were
  MD5-verified against Figshare and **load with `strict=True`: 0 missing keys, 0
  unexpected keys, 0 shape mismatches.** Contents: `epoch 99, loss 2.368` and
  `epoch 71, loss 2.279`. The loss is MAE against ground-truth height, so those are
  roughly **2.3 m mean absolute error on their own domains**.
- **Checkpoints are safe to load**: they open with `torch.load(..., weights_only=True)`,
  so no arbitrary-code pickle risk. The repo itself makes **no network calls, no
  subprocess calls, no `eval`/`exec`**, and writes only under its own working
  directory (one commented-out `/root/autodl-tmp/` path remains from the authors'
  cloud GPU box).
- **Inference runs end to end** on a 1024x1024 tile (verified on Apple MPS; the
  repo's own `test.py` hardcodes `device="cuda"` and would need a one-line change).
- **Exact input contract** (this is what Stage 1 must feed):
  - `forward(depth, img)` &mdash; note the depth argument comes **first**.
  - `img`: `[B, 3, 1024, 1024]`, divided by 255 then ImageNet-normalized
    (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) &mdash; the same
    normalization Depth Anything V2's own processor uses.
  - `depth`: `[B, 1, 1024, 1024]`, **raw values with no normalization whatsoever**.
    `ToTensor` passes the depth branch through untouched.
  - Output: `[B, 1, 1024, 1024]`, **absolute height in metres**, compared directly
    against ground truth with no rescaling.
  - Native resolution is 1024x1024 (encoder downsamples 16x to 64x64; decoder is
    four PixelShuffle(2) stages). **This matches GAMUS tiles exactly.**
- **Ground-truth handling quirk:** `loaddata.py` casts the target height raster to
  `uint16` before training, which **quantises height to integer metres and would
  wrap negative values to ~65535**. GAMUS DC/NYC tiles contain genuine negatives, so
  this code path must not be reused unmodified on GAMUS.
- **Figshare provides the Swiss (14.7 GB) and HK (2.2 GB) datasets but NOT
  DFC2019/Track1** (IEEE-licensed), only its split lists. The Swiss and HK splits
  reference Gaofen-7 (`GF07_..._Ortho_*.tif`) imagery.

**[UNVERIFIED]**
- **Which checkpoint corresponds to which dataset is not documented.** Two of the
  three files are both named `best_model.pth` and the Figshare description does not
  say. Mapping them to Track1/Swiss/HK requires contacting the authors or inferring
  from behaviour.
- The third checkpoint (`104best_model.pth`) was not yet integrity-verified &mdash;
  Figshare repeatedly reset the connection mid-download.
- ~~The relative-depth scaling convention is not recoverable from the code.~~
  **RESOLVED BY EXPERIMENT 2026-09-24 &mdash; see &sect;4.5.**

**[VERIFIED &mdash; qualitative run on a GAMUS tile, no accuracy metrics computed]**
Fed our Stage 1 (Large) relative depth plus the RGB for GAMUS tile `DC_01_25`:
- Structure is recovered: buildings appear as **discrete, coherent raised footprints**
  against flat ground, and the scene-wide low-frequency tilt present in the Stage 1
  relative depth is **removed** &mdash; which is exactly the job the architecture claims.
- Magnitude is far too low: predicted mean **1.6 m** and p95 **7.3 m**, against the
  GAMUS nDSM's mean **11.0 m** and p95 **33.6 m**.
- Trees are largely missed, the same weakness Stage 1 shows on these leaf-off tiles.
- Sensitivity to the depth convention is large: normalizing the depth branch to
  `[0,1]` collapses the output almost to zero (mean 0.01 m), while raw values and a
  `[0,255]` rescale give plausible-looking ranges. **The under-prediction is
  therefore not cleanly separable from a convention mismatch.**

**Assessment: a warm start for fine-tuning on GAMUS, not a zero-training baseline.**
None of these checkpoints saw GAMUS. Track1 is WorldView-3 satellite; Swiss and HK are
Gaofen-7 satellite; GAMUS is 0.33 m/px aerial over DC/NYC/PHL. The qualitative run
shows the model transfers *structure* but not *scale* to GAMUS. Practical consequences:
- **The cloud-GPU question is reduced, not removed.** Fine-tuning 5.37M parameters
  from a trained initialisation on GAMUS is far cheaper than training from scratch,
  and is plausibly feasible on a single consumer GPU.
- Do **not** ship these checkpoints as a Tier A result on their own.
- Resolving the depth-scaling convention is the highest-value next step, and is a
  prerequisite for any meaningful number. Ask the authors, or calibrate empirically
  against their Swiss/HK data, which Figshare does provide.

### 4.4 Correlation is a Stage 1 property, and it caps Tier C [VERIFIED 2026-09-24]

Found while diagnosing a single low correlation reported by the platform. The
result generalises well beyond that tile and constrains the Stage 2 roadmap.

**Correlation is invariant under Tier C's fit.** Tier C applies one affine
transform per tile, and correlation is unchanged by any positive affine
transform. So the correlation between a calibrated prediction and the reference
is exactly the correlation between the *raw Stage 1 relative depth* and the
reference. Verified empirically: across 12 independent anchor draws on one tile
the RMSE moved (11.852&ndash;12.987 m) while the correlation was **0.157 in every
single draw**, identical to `corr(stage1_depth, nDSM)` computed on raw pixels.

**Consequence: correlation measures Stage 1, not Stage 2.** Reporting it as a
calibration result is a mislabelling, not merely a confusing presentation.

**The exact relationship.** For an optimal affine fit,

```
RMSE = truth_std * sqrt(1 - r^2)
```

Verified to **0.000000 m** error across five tiles spanning r = &minus;0.125 to
+0.572 (DC_01_25, NYC_29903, PHL_6547, DC_43_50, PHL_6420).

**Why this matters for the roadmap.** Any calibration restricted to a *global*
transform is capped by that identity. Tier C already extracts exactly what
Stage 1's correlation permits and cannot do better by construction &mdash; more
anchors, a robust fitter or a better anchor layout can only approach the bound,
never pass it. Improving accuracy beyond it requires a **spatially varying**
mapping, which is the quantified justification for Tier A's architecture
(cross-modal fusion producing a per-pixel height, not a per-tile scale). Two
corollaries worth keeping in mind: a constant predictor scores exactly
`truth_std`, so Tier C beats it only insofar as `r` is non-zero; and reporting
`truth_std` alongside RMSE is what lets a reader separate a hard scene from a
bad prediction.

**Correlation tracks land cover, not flatness.** Across the 45-tile val sample:

| Relationship | Pearson r |
|---|---|
| correlation vs **tree** fraction | **&minus;0.376** |
| correlation vs **building** fraction | **+0.486** |
| correlation vs scene relief (truth_std) | +0.032 (none) |

Best tile NYC_29533 (61% building, 0% tree): **r = 0.941**. Worst canopy-dominated
tile NYC_25543 (59% tree): **r = 0.005**. Flatness does **not** explain low
correlation in general &mdash; only for genuinely flat scenes, where the metric is
unstable for want of signal.

**Per-tile distribution, 45 val tiles (Stage 1 Large):**

| Statistic | Value |
|---|---|
| median | **+0.417** |
| p5 / p25 / p75 / p95 | &minus;0.011 / +0.171 / +0.572 / +0.826 |
| range | &minus;0.125 &hellip; +0.941 |
| below 0.2 | **13/45 (29%)** |
| negative | **4/45 (9%)** |
| by city | PHL **+0.538**, DC **+0.382**, NYC **+0.251** |

Near-zero correlation is routine, not exotic. Any demo should expect it.

**The inverted-fit root cause is CLOSED.** The negative fitted scales recorded in
&sect;4.3 are not a numerical defect: a negative scale is the *correct*
least-squares answer when Stage 1 anti-correlates with the reference. The six
affected tiles average **r = +0.008** against **+0.449** for the rest, and every
one sits in the bottom 10 of 45 by correlation. The containment guard stays, but
it should be understood as **containing a Stage 1 failure, not fixing a fitting
error** &mdash; the fit was right about the data it was given.

**[BUG FIXED 2026-09-24, found during this diagnosis]** `GCPCalibrator` seeded
anchors from `hash((seed, stem))`. Python randomises string hashing per process,
so identical commands drew different anchors on every run, contradicting the
documented reproducibility guarantee. Now CRC32-based and stable. Re-measuring
val with the stable seed gives DC 7.185 / NYC 5.558 / PHL 2.619 against the
previously recorded 7.166 / 5.539 / 2.623 &mdash; within anchor-draw noise, so no
published figure is invalidated.

### 4.5 RDAH-Net depth-input convention: RAW float32 [VERIFIED 2026-09-24]

**Conclusion: the checkpoints expect raw, unnormalised Depth Anything V2 output
&mdash; float32, in DAv2's native numeric range (tens to low hundreds). Not a
per-image normalised 16-bit raster.** Established by experiment, not by reading
the code.

**Evidence from the repo (inconclusive on its own).** Depth files share the RGB
filename with a `.tif` extension (`--prefix_depth` joined to e.g.
`OMA_129_013_RGB.tif`). There is no dataset-preparation script, no
depth-generation code, and no README description of how the rasters were
written. `to_tensor` can reach a float32 path (PIL mode `F`), a uint16 path
(`I;16`) and a uint8 path, so all three remain possible from the code alone.
**The earlier inference from the `I;16` branch is withdrawn:** `nyu_transform.py`
is 467 lines of lifted NYU-Depth augmentation boilerplate (`rotate_right`,
`Lighting`, `Saturation`, `ColorJitter`&hellip;), so that branch is inherited code,
not a signal about the authors' own files. Their own `tifffile.imwrite` calls
write float32 TIFFs, which is weak supporting evidence for float32 rasters.

**Experiment.** Five building-dominated GAMUS tiles across three cities, chosen
for high Stage 1 correlation so that both conventions had a fair chance
(&sect;4.4 shows canopy tiles would have made the test uninformative):
NYC_29533 (r=0.941), DC_46_32 (0.846), PHL_6231 (0.845), DC_50_32 (0.753),
PHL_6640 (0.707). All five have **0.00% fill**, so the `-5.000` masking issue
does not arise; the mask was applied regardless. Depth came from our own
`run_stage1.py` (Depth Anything V2 Large). Every variant was routed through the
authors' own `ToTensor`. All three checkpoints were run: 5 tiles x 3 conventions
x 3 checkpoints = 45 runs.

| Convention | mean MAE | mean RMSE | max predicted | pixels with abs > 1000 m |
|---|---|---|---|---|
| **A raw float32** | **4.06 m** | **7.02 m** | **25.2 m** | **0** |
| B1 uint16, loaded as their code loads it | 707 m | 1387 m | 12,389 m | 3,212,966 |
| B2 uint16, int16 wrap repaired | 435 m | 814 m | 8,243 m | 2,135,899 |

Option B fails under **both** loading interpretations, so the `I;16` signed-int
wrap is not the cause &mdash; the magnitude is. No NaN or infinity was produced by
any run.

**Option A beats a constant-height predictor on all five tiles** (RMSE vs
`truth_std`): NYC_29533 1.95/3.52, PHL_6231 2.12/3.59, PHL_6640 3.07/4.01,
DC_50_32 10.53/10.92, DC_46_32 11.95/13.22.

**The earlier ratio puzzle is largely explained by tile choice.** The 7.0x mean
versus 4.6x p95 disagreement came from DC_01_25, a canopy tile with r=0.157. On
these building-dominated tiles the two ratios agree, and for three of five they
are near unity: PHL_6231 0.9x/1.0x, PHL_6640 0.9x/0.8x, NYC_29533 1.0x/1.3x.
The two downtown DC tiles still under-predict (3.2x/2.6x and 3.5x/2.8x) &mdash;
consistent ratios, so a compression of tall structure rather than a second
scaling fault. **[UNVERIFIED]** whether that residual is the aerial-vs-satellite
domain gap or a height-range limit of the checkpoints.

**Checkpoint ranking on GAMUS** (Option A, mean RMSE over the five tiles):
`104best_model` **6.18 m**, `best_model` (B) 7.10 m, `best_model` (A) 7.77 m.
This does not identify which dataset each was trained on; it only says which
transfers best here.

**Loader modification:** none for Option A or B1. Option B2 changed exactly one
line &mdash; reading `I;16` as `np.uint16` instead of `np.int16` &mdash; and is
therefore *not* their code path; it is reported separately for that reason.

**Tier B &mdash; immediately usable, real pretrained weights exist, lower accuracy ceiling: IM2ELEVATION.**
- Paper: *IM2ELEVATION: Building Height Estimation from Single-View Aerial Imagery*, Liu, Krylov, Kane, Kavanagh, Dahyot. *Remote Sensing* 2020, 12, 2719. DOI 10.3390/rs12172719.
  - Paper (free, open access): `https://www.mdpi.com/2072-4292/12/17/2719`
- **Real, verified GitHub repo with a downloadable trained checkpoint:** `https://github.com/speed8928/IMELE`
  - Pretrained weight download (Google Drive, linked from the repo): `https://drive.google.com/file/d/1KZ50MQY5Fof8SAoJN34bxnk7mfou4frF/view`
  - Training dataset used (Dublin aerial imagery, "OSI"), also linked from the repo, useful reference for their data format.
- This is a genuinely usable pretrained model, trainable on day one with zero training time. It is **not** the best-performing method in RDAH-Net's own comparison table (RDAH-Net beats it, and the RDAH-Net paper notes IM2ELEVATION can produce near-flat, low-detail predictions when tested outside its training domain), but it is real and it works right now.
- **Recommended use:** ship it as the day-one working baseline so the full pipeline is demoable immediately, and/or fine-tune it on DFC2019 or GCP-labeled ISRO-style patches as a warm start, which is generally more sample-efficient than training Tier A from random initialization.

**Tier C &mdash; no training required. SPLIT INTO TWO PATHS (2026-09-23), because
only one of them is testable on GAMUS.**

The original description here ("fetch the overlapping SRTM tile and regress
against it") is **not executable on our primary dataset**. GAMUS tiles carry no
CRS and no affine transform, so there is no way to determine which SRTM tile
overlaps them. That is a property of the data, not a gap in the code.

| Path | Needs georeferencing? | Testable on GAMUS | Status |
|---|---|---|---|
| **GCP anchoring** (`src/stage2_calibration/gcp.py`) | No | **Yes** | **Built and measured** |
| **DEM anchoring** (`src/stage2_calibration/srtm.py`, `dem.py`) | **Yes** | No | **Built 2026-09-24**; raises `NotGeoreferencedError` without a CRS. Source is pluggable, default Copernicus GLO-30 since 2026-09-27, SRTM retained as fallback. See &sect;4.6 and &sect;4.8 |

**Read the table's first column carefully: only the DEM row says yes.** GCP
anchoring produces absolute metres on imagery with no CRS at all, which is how
&sect;4.2's GAMUS numbers exist. The gate order is reference heights first,
georeferencing second (&sect;3).

The two share their fitting half; only anchor *acquisition* differs &mdash; which
is why the DEM path is mostly plumbing. Validating it needed separately
sourced georeferenced imagery; that has now been done (&sect;4.6, &sect;4.8). Its
accuracy ceiling is the reference DEM's own vertical accuracy &mdash; &lt;4 m
(LE90) for the GLO-30 default, ~16 m for SRTM &mdash; a floor to beat, never
a target, and nothing from it may imply sub-metre accuracy.

### 4.1 GCP anchoring: what was built

Simulates the problem statement's sparse-GCP scenario. A small number of pixels
are sampled from the tile, their true height is read from the GAMUS nDSM, a
transform from relative depth to metres is fitted on **only those points**, and
applied across the whole tile.

- **Fitters are pluggable** (`fitters.py`): `affine`, `robust_affine`
  (iterative MAD-based outlier trimming), `polynomial2/3`. An MLP can be added
  to the registry without touching the calibrator.
- **Anchor strategies are configurable** (`anchors.py`): `random`,
  `stratified`, `grid`.
- **Anchors are drawn only from pixels that survive masking**, so a DC
  `-5.000` fill pixel can never become a control point.
- **Fitting pixels are strictly excluded from scoring.** The calibrator returns
  the anchor mask, the harness subtracts it (counted as `fitting_points`), and
  it aborts if any fitting pixel survives into the scored set. Verified on the
  real run: **0 fitting pixels scored**.

### 4.2 FIRST MEASURED NUMBERS (2026-09-23)

> **Superseded for absolute accuracy by §4.3 (2026-10-11).** The overall
> RMSEs below come from a 45-tile sample that was never recorded and cannot
> be reproduced; the whole-split figures are DC 6.50, NYC 5.65, PHL 2.58.
> What is kept here is the **anchor-count study**, which compares the same
> pipeline against itself at 5, 10, 25, 50 and 100 anchors: that comparison
> is about relative behaviour and still stands, and it is the reason the
> deployment advice is 25 anchors minimum.

**Config:** Stage 1 Depth Anything V2 **Large**, `max_tile_size` 1024,
`overlap` 128 (single-tile path &mdash; GAMUS tiles are exactly 1024x1024).
Tier C GCP, `stratified` anchors, `affine` fitter.
**Evaluated on the frozen `val` split** (`configs/eval_splits.json`),
45 tiles, 15 per city. **`test` remains untouched.**
Masking: `fill_values=[-5.0]`, floor clause negative-only, class 0 excluded,
tile excluded above 20% invalid ground truth. Removed across the run:
3,125,708 unlabeled, 480,824 fill, 4,210 fitting points, 0 negative/non-finite.

Baseline is a **constant-height predictor fitted on the same val tiles it is
scored on** &mdash; an *oracle* constant, i.e. the hardest constant to beat.

**Overall RMSE (m), per city &mdash; never pooled:**

| City | Oracle constant | Tier C (n=100) | Improvement |
|---|---|---|---|
| DC | 9.592 | **7.176** | 25% |
| NYC | 6.518 | **5.572** | 15% |
| PHL | 4.244 | **2.623** | 38% |

**Tier C beats the oracle constant baseline in every city.** That is the first
real accuracy result on this project.

**Accuracy vs anchor count (RMSE, m):**

| Anchors | DC | NYC | PHL |
|---|---|---|---|
| 5 | 7.863 | **8.894** | 3.605 |
| 10 | 7.707 | 6.828 | 2.993 |
| 25 | 7.342 | 5.688 | 2.701 |
| 50 | 7.207 | 5.730 | 2.652 |
| 100 | 7.176 | 5.572 | 2.623 |

Returns flatten after ~25 anchors; 25 to 100 buys under 0.25 m in every city.
**At 5 anchors NYC is *worse* than the constant baseline (8.894 vs 6.518)** &mdash;
too few control points and the fit is worse than not calibrating at all. A
deployment should budget ~25 GCPs per tile, and never fewer than 10.

**Strategy/fitter (n=25, RMSE m):** differences are small and not decisive
(DC 7.25-7.94, NYC 5.69-6.77, PHL 2.67-2.89). Notably **`robust_affine` was
consistently *worse* than plain `affine`** in every city &mdash; trimming
"outliers" removes the genuinely tall anchors (buildings, trees) that carry the
scale information, biasing the fit toward flat ground.

### 4.3 Per-class results on the full validation split [VERIFIED 2026-10-11]

> **This section was rewritten on 2026-10-11.** It previously reported a
> 45-tile sample (15 per city) with DC 7.18 / NYC 5.57 / PHL 2.62 overall and
> per-class figures from that sample. Those tiles were "whatever had been
> converted locally", were never recorded, and cannot be reproduced; the
> sample is therefore **superseded, not corrected**. The figures below come
> from the whole frozen `val` split and agree with the old sample to within
> 1.63 m on every class, with the same per-city ordering. The old numbers are
> left in §4.2's anchor-count study, which is about *relative* behaviour
> across anchor counts rather than about absolute accuracy.

**Run:** Stage 1 Depth Anything V2 Large → Tier C GCP (100 stratified anchors,
affine) → the validation harness, over **1,075 of the 1,076 tiles** in the frozen `val` split, 1.07 billion scored pixels, 48 minutes. Masking is the harness's default rule; control points are excluded from scoring. One tile, **NYC_32474, is not included**: its labels use the value 255, which is outside the known GAMUS set, and the converter refuses an encoding it does not know rather than reinterpret it. A further 15 DC tiles were excluded by the masking rule for more than 20% invalid ground truth. Produced by `tools/measure_class_error.py --fetch-split val`; the result is `src/stage3_render/data/class_error.json`, which the viewer reads.

**Overall RMSE per city, against an oracle constant-height baseline fitted on the same pixels** (`class_error_baseline.json`):

| City | Tier C | Oracle constant | Gain | Constant used |
|---|---|---|---|---|
| DC | **6.50 m** | 9.08 m | +2.58 m (28%) | 6.93 m |
| NYC | **5.65 m** | 7.46 m | +1.81 m (24%) | 4.98 m |
| PHL | **2.58 m** | 3.30 m | +0.72 m (22%) | 1.89 m |

**Per-class RMSE (m), Tier C vs that oracle constant.** Bold is the model where it wins:

| City | ground | low-veg | building | road | tree | water |
|---|---|---|---|---|---|---|
| **DC** | **4.59** vs 6.89 | **5.71** vs 6.43 | **5.50** vs 9.01 | **5.51** vs 6.78 | **8.97** vs 12.45 | 8.55 vs 8.42 (**worse**) |
| **NYC** | **2.42** vs 4.94 | **4.01** vs 4.79 | **3.11** vs 5.49 | **3.61** vs 4.90 | **8.46** vs 10.89 | **1.10** vs 5.59 |
| **PHL** | **1.60** vs 1.86 | **1.61** vs 1.86 | **2.78** vs 5.41 | **1.56** vs 1.90 | **4.53** vs 4.86 | **0.68** vs 1.93 |

**Tier C beats the oracle constant in 17 of the 18 city-class pairs.** The one it does not is **DC water**, 8.55 m against the baseline's 8.42 m — 0.13 m worse, on 122,008 pixels, the smallest reported class in the table and barely over the harness's 100,000-pixel floor. A flat constant is hard to beat on water, which really is flat; the depth model puts texture on it.

**Trees remain the worst class everywhere** (DC 8.97, NYC 8.46, PHL 4.53), which is the same pattern the 45-tile sample showed and the same one §9 explains: DC's tiles are bare winter deciduous, so the photograph shows ground through the branches while the LiDAR nDSM still records canopy. **Buildings are where the method earns its keep** — it beats the constant by 39% in DC, 43% in NYC and 49% in PHL.

**Three classes the 45-tile sample had to withhold now have coverage**: DC water (122,008 px), NYC ground (3,197,882 px) and NYC water (9,442,562 px). Nothing in the full split falls below the reportable floor.


### 4.6 SRTM anchoring: built, and measured on real georeferenced imagery [VERIFIED 2026-09-24]

> **Superseded in part by &sect;4.8 and &sect;4.9 (2026-09-27).** The DEM source
> is now pluggable and Copernicus GLO-30 was evaluated as a replacement: it
> works, needs no credential, and changes the answer by ~0.004% (&sect;4.8).
> More importantly, the +0.24 correlation quoted below is barely above what a
> plain grey channel scores on the same scene (+0.2173), so much of it may be
> snow/rock albedo rather than recovered terrain &mdash; see the controls in
> &sect;4.9 before quoting this number.

**What was built.** `src/stage2_calibration/dem.py` fetches SRTM; `srtm.py`
reprojects it onto the image pixel grid and hands the result to the existing
`GCPCalibrator` as a reference raster. That reuse was the right call: once the
DEM is on the image grid it *is* a dense reference height raster, so every
piece of the GCP machinery applies unchanged &mdash; anchor-sampling strategies,
the affine fitters, the strict fit/eval disjointness, the containment guard and
the inverted-fit fallback. Nothing in the calibration half is SRTM-specific.

**DEM source: SRTM 1-arcsec via the Skadi endpoint on the public
`elevation-tiles-prod` S3 bucket**, i.e. unmodified `.hgt.gz` cells over plain
HTTPS with **no API key and no login**. The alternatives were rejected on
exactly that ground: OpenTopography returns HTTP 401 without a key (checked,
not assumed), EarthExplorer needs an account, and Earth Engine needs a service
account. A demo that needs a credential is a demo that fails in front of a
judge. Fetched cells are cached to disk, and `LocalDEMSource` reads a bundled
or pre-cached tile, so `allow_network=False` is a fully supported mode &mdash;
tests and the offline demo path both run through it.

**The ground-versus-surface mismatch is real and is the governing limitation of
this path.** SRTM samples *terrain* at 30 m postings; it cannot see a building
or a tree crown. Stage 1 depth describes the *surface* &mdash; roofs, canopy.
In an urban scene the two differ by precisely the quantity a DSM exists to
report, so fitting one to the other regresses away the signal. Two consequences
were designed for:
- `prefer_ground=True` (the default) restricts anchors to ground-like pixels via
  a morphological low-percentile mask over a 3&times;3 block neighbourhood, so
  the fit compares terrain against terrain. (The first implementation compared
  each block only against itself, which selected rooftops as "ground" whenever a
  structure filled a whole block. A test caught it.)
- The path is only meaningful at **km scale**. A 1024 px tile at 0.33 m/px spans
  ~11&times;11 SRTM cells &mdash; not enough independent anchors to fit anything.
  Scenes need kilometres of genuine relief, not a flat urban crop.
Its ceiling is SRTM's own **~16 m vertical accuracy**, surfaced in the UI beside
every number this path produces, and nothing from it may imply sub-metre
accuracy.

**Test imagery.** Sentinel-2 L2A scene `S2A_32TLS_20260922_1_L2A` (Earth Search
STAC, 0% cloud), windowed to 2500&times;2500 px at 10 m/px over the
Zermatt/Matterhorn area, EPSG:32632, 7.4956&ndash;7.8237&deg;E /
45.8755&ndash;46.1043&deg;N. Roughly 2,200 m of real relief, which is what this
path is for. This was also the first run of the tiling path on real
non-GAMUS data: 9 tiles (3&times;3), full platform run in 8.8 s, output
absolute elevation 2263.92&ndash;2971.08 m.

**The result is honest but negative: the SRTM path runs end to end and does not
beat the constant baseline on this scene.** Calibrated RMSE **513.2 m** against
an oracle constant-height baseline of **519.0 m** (whole scene); on a
single-tile crop, 398.8 m against 418.7 m. This is not a bug in the calibration
&mdash; it is &sect;4.4 restated. Whole-scene correlation between Stage 1 depth
and SRTM terrain is only **+0.24**, and the &sect;4.4 identity
`RMSE = truth_std x sqrt(1 - r^2)` reproduces the measured RMSE exactly. The
underlying fact is the orbital-scale compression problem from &sect;2:
**monocular depth from a single satellite image carries very little information
about absolute terrain elevation over kilometres.** Tier C's usable regime is
the one &sect;4.2 measured &mdash; per-tile structure against a local reference
&mdash; not continental-scale terrain.

**Tile-alignment drift is visible on real data, and it is harmful here.**
Per-tile fitted alignment scales across the 9 tiles were
`[1.0, -0.018, -0.008, 0.811, -0.266, -0.130, 0.167, -0.327, -0.222]` &mdash;
**six of nine negative**, i.e. the alignment step inverted those tiles. Tile 0,
the untouched seed, correlates **r = +0.70** with SRTM; every corrected tile is
worse. Whole-scene correlation is **+0.153 with alignment on** versus **+0.242
with it off**. So the drift characterised earlier as systematic and linear in
hop count is not merely cosmetic on this class of imagery. Left unfixed this
session by instruction; it is not blocking (the path runs, and the result is
baseline-bound for the correlation reason above), but **fixing tile alignment is
now the highest-value Stage 1 repair**, and it should be evaluated on this
scene.

**Also fixed while verifying by looking** (two bugs, neither found by tests):
SRTM-calibrated scenes rendered "No absolute calibration was possible" in the
results panel because it branched on `path !== 'gcp'`; and the 3D canvas came up
blank for the Alps scene, whose root cause turned out to be that mesh horizontal
spacing was in *vertex* units rather than metres. That second one was a live
correctness bug well beyond this scene: **"1.0x exaggeration" was not true scale
whenever pixel size differed from 1 m** &mdash; GAMUS at 0.33 m/px had a silent
~3x vertical stretch. Mesh spacing now comes from `pixel_size_m`.

### 4.7 Tile alignment is not fixable as specified, and is now off by default [VERIFIED 2026-09-24]

Alignment was built on one premise: Depth Anything V2's output is valid only
up to an arbitrary affine transform *per forward pass*, so two neighbouring
tiles of the same terrain can be reconciled by fitting one scale and one shift
on their overlap. **That premise is false on real imagery, and the synthetic
tests that endorsed it could not have detected the failure.**

**Why the synthetic test disagreed.** `test_per_tile_affine_scrambling_is_undone_by_alignment`
builds every tile as `truth_crop * s + b` from *one* truth image. Every overlap
therefore contains two exactly-affine views of identical pixels. Measured:
**38 of 38 overlapping pairs have |r| = 1.000000.** Ordinary least squares
recovers an exact relation from an exact relation, so the test cannot fail. It
was testing `fit_scale_shift`'s algebra, not alignment.

**What real overlaps look like.** Two independent forward passes over the same
ground, compared on the pixels they share:

| Scene | mean \|r\| over overlaps | pathology |
|---|---|---|
| Zermatt (Sentinel-2, 2500&sup2; @10 m, high alpine relief) | 0.57 | 6 of 20 pairs below 0.25; 3 negative |
| Pune (Sentinel-2, 2500&sup2; @10 m, Deccan plateau + urban) | 0.74 | **8 of 20 pairs negative**, worst &minus;0.84 |

Weighted OLS gives `scale = r &middot; sd_ref / sd_src`. Two things follow, and
both were observed:
- **Attenuation.** Fitting j onto i and i onto j gives slopes whose product is
  exactly r&sup2;, not 1. Even the best-behaved real pairs sit at 0.84&ndash;0.95,
  so the estimate is systematically shrunk.
- **Arbitrary sign.** Where r &asymp; 0 the fitted scale is noise about zero and
  its sign is a coin flip. On Zermatt this produced scales of
  `[1.0, -0.018, -0.008, 0.811, -0.266, -0.130, 0.167, -0.327, -0.222]`:
  six inverted tiles, and several effectively multiplied by zero, which
  replaces a tile's terrain with a constant.

Three candidate explanations were tested and two were ruled out. **Spearman
rank correlation tracks Pearson almost exactly** in every overlap (mean 0.576
vs 0.569), so this is *not* a monotone non-linearity that an affine map merely
fails to express — the two passes genuinely disagree about the ordering of the
same ground. **Overlap relief is not the problem either**: the strips carry
terrain standard deviation comparable to the tiles they sit in. There is a mild
edge effect (a tile's own agreement with SRTM rises from |r| 0.22 within 64 px
of the crop edge to 0.49 near its centre), which contributes but does not
account for the sign flips. The honest conclusion is the first one:
**a single affine transform is the wrong model for the relationship between two
neighbouring monocular predictions.**

**Measured alternatives.** Whole-scene |r| against SRTM (the figure of merit,
since §4.4 shows Tier C's error is governed by r&sup2; and Stage 2 may fit a
negative scale):

| Strategy | Zermatt \|r\| | Pune \|r\| |
|---|---|---|
| **no alignment** (the new default) | 0.242 | 0.155 |
| sequential OLS scale+shift (what shipped) | **0.153** | **0.066** |
| sequential, scale clamped positive | 0.183 | 0.056 |
| sequential, ridge toward s=1 | 0.289 | 0.335 |
| sequential, symmetric/TLS scale | 0.027 | 0.255 |
| sequential, scale only when r&sup2; &gt; 0.5 | 0.275 | 0.422 |
| sequential shift only (no scale) | 0.306 | 0.368 |
| anchor every tile to a downsampled whole-image pass | 0.221&ndash;0.255 | 0.407&ndash;0.449 |
| **global shift-only least squares, no chain** | **0.332** | **0.504** |

**The shipped behaviour is worse than doing nothing on both scenes**, which is
why it is now off by default. Every variant that fits a *scale* is fragile; every
variant that fits only an *offset* is not. The best candidate by a clear margin
is a **global weighted least-squares solve for one offset per tile over all
overlaps at once, gauge-fixed by sum(offsets) = 0** — one parameter per tile,
no sequential chain, no drift to accumulate, structurally unable to invert or
flatten a tile. It recovers the large-scale trend that per-tile relative
normalisation destroys, which is what alignment was supposed to do, restricted
to the one parameter that is actually identifiable. Visually it removes the
tile-shaped terraces that are plainly visible in the unaligned render, while
the OLS render collapses most of the scene to a flat plateau.

#### 4.7.1 The replacement, built and validated [2026-09-25]

**Implemented**: `solve_tile_offsets` in `src/stage1_depth/tiling.py`. One
additive offset per tile, no scale parameter at all, solved as a single
weighted least-squares problem over every overlapping pair at once
(`min sum_ij w_ij (b_i - b_j - d_ij)^2`), gauge-fixed by `sum(b) = 0`. The
normal equations are a weighted graph Laplacian plus a rank-one gauge term.
There is no sequential chain, so there is no drift to accumulate and the
answer does not depend on the order tiles arrive in.

**Weighting: inverse variance of the offset estimate**, `n_eff / var(upper -
lower)`, with `n_eff` Kish's effective sample size for the per-pixel blend
weights. This is not a tuned constant &mdash; it is the best linear unbiased
weighting for a set of mean-difference observations, so it falls out of what
the estimate *is*. It also handles bad pairs for free, because
`var(upper - lower) = var_u + var_l - 2 r sd_u sd_l` is largest exactly when
the two predictions disagree or anti-correlate. Per-pixel weights are the
product of the two tiles' feather weights, so a pixel counts only where both
tiles are confident. Two guards: the variance is floored (only exactly-equal
predictions reach it, which happens in synthetic tests and essentially never
in real data), and the spread of pair weights is capped at 1e6 so one
near-perfect overlap cannot become a hard constraint that silences the rest.

> **Read with &sect;4.9 (2026-09-27).** The selection metric below is
> whole-scene |r|, and that metric rewards the creation of a large-scale planar
> ramp. Alignment raises the planar fraction of the depth field from 10&ndash;18%
> to 77&ndash;80% on Pune and Madrid, and their gains here do not survive
> detrending. Zermatt's and Mumbai's do. **The re-run was done on 2026-09-27
> (&sect;4.9.1): alignment survives the detrended metric too, 0.2209 against
> 0.1319 mean \|r\|, and stays on by default.** Quote &sect;4.9.1's figures
> rather than this table's when the question is whether alignment helps.

**Validation, four real georeferenced Sentinel-2 scenes**, 2500x2500 at 10 m,
9 tiles each, whole-scene |r| against SRTM:

| Scene | character | no alignment | sequential OLS (old) | **global shift (new)** |
|---|---|---|---|---|
| Zermatt | high-relief alpine | 0.2423 | 0.1533 | **0.3052** (+26%) |
| Pune | Deccan plateau + urban | 0.1546 | 0.0662 | **0.4449** (+188%) |
| Madrid | inland, dense urban, low relief (sd 43 m) | 0.1721 | 0.0747 | **0.2711** (+58%) |
| Mumbai, land only | coastal, dense urban | 0.1501 | 0.0923 | **0.1747** (+16%) |
| Mumbai, whole scene | *(38% sea, see below)* | 0.3011 | 0.0478 | 0.2488 (&minus;17%) |

**The Mumbai caveat, stated plainly because the masking choice was made after
seeing that it changes the answer.** 38% of that scene is sea, where SRTM is a
constant near 0 rather than a measurement. Whole-scene correlation there is
dominated by coastline detection, not elevation: **a map that did nothing but
label water 0 and land 1 scores r = +0.3948 on that scene**, higher than any of
the three methods. Under this project's standing rule that every metric carries
its masking rule and that constant fill is masked (the same rule that masks
GAMUS's &minus;5.0 fill), the valid figure is the land-only one, and the
land-only figure improves. The `<= 5 m` mask is a strict no-op on the other
three scenes (0.0% of pixels), so it is a uniform rule and not a per-scene
tweak. Madrid was added specifically as a fourth, water-free scene of low
relief so the decision would not rest on a masked number.

**Default: ON**, on that reading. If you prefer the stricter reading &mdash;
unmasked whole-scene |r| on all scenes &mdash; Mumbai fails it and alignment
should go back to off; that is a one-line change to `configs/default.yaml`.

**Visual check.** On Madrid, the unaligned render shows a hard straight-edged
terrace running across the scene at a tile boundary; the aligned render is
continuous. Zermatt's unaligned tile-shaped plateaus are likewise gone.

**Tests** (`tests/test_tiling.py::TestOffsetSolver`, `TestOverlapOffset`,
`TestGlobalShiftAlignment`) are built to be capable of failing, which the
previous suite was not. The known-answer test asserts on its own overlap
correlations (mean |r| < 0.45, min < 0.15) so it cannot silently degrade into
the old vacuous case. Others pin the structural guarantees: tile interiors must
be pure translations of the prediction (catches any reintroduced scale), the
answer must not depend on tile arrival order (catches any reintroduced chain),
offsets must sum to zero (catches a gauge that pins one tile and lets the whole
scene drift), and a low-confidence pair must not overrule confident ones
(catches weights being silently uniform &mdash; it asserts the uniform-weight
answer *would* differ).

**Bug caught during the build**, by the order-invariance test: the first
implementation parked an overlap strip only when the lower-indexed tile arrived
first, so adding tiles in reverse order produced zero observations and silently
skipped alignment entirely.

**Still open and explicitly out of scope**: the overlap-band anomaly recorded
above. Agreement with SRTM inside overlap bands remains far worse than in tile
interiors for every strategy including no alignment, which points at the
feathered blend rather than at alignment.

**Caveat on both test scenes.** Stage 1's own agreement with SRTM is weak here
(whole-tile |r| ranges 0.01&ndash;0.68 on Zermatt, and flips sign across tiles on
Pune). These scenes discriminate between alignment strategies well; they do not
establish that any of them makes Stage 1 good at orbital-scale terrain, which
§4.6 shows it is not.

**Secondary observation, unexplained.** On Zermatt, agreement with SRTM inside
the overlap bands (|r| &asymp; 0.03&ndash;0.07) is far worse than inside tile
interiors (|r| &asymp; 0.44&ndash;0.52) **for every strategy including no
alignment**. That points at the feathered blend of two disagreeing predictions
rather than at alignment. Worth a look; not investigated here.

### 4.8 Copernicus GLO-30 evaluated as a replacement DEM source: works, changes nothing [VERIFIED 2026-09-27]

**The hypothesis.** SRTM has a ~16 m vertical accuracy ceiling and is a
bare-terrain product, so it carries the ground-versus-surface mismatch of
&sect;4.6. Copernicus DEM GLO-30 is specified at **&lt;4 m absolute vertical
accuracy (LE90)** and is **itself a DSM** &mdash; ESA's COP-DEM specification
describes it as representing "the surface of the Earth including buildings,
infrastructure and vegetation", on datum EGM2008 (EPSG:3855). Both figures are
LE90, so they are directly comparable with SRTM's 16 m. The expectation was that
it would reduce the *structural* mismatch, not merely the noise floor.

**Access: AWS Open Data, no credential.** Verified live, `HTTP 200` on an
anonymous HTTPS GET with no signature and no account, for tiles over both the
Alps and Rajasthan. The alternatives were rejected on the same ground as for
SRTM: the Copernicus Data Space Ecosystem's own S3 endpoint needs an account
plus S3 keys, Earth Engine needs a service account. Tiles are plain COGs and are
cached to disk exactly as SRTM tiles are, so `allow_network=False` remains a
supported offline mode. Implementation: `CopernicusGLO30Source` in
`src/stage2_calibration/dem.py`. **SRTM is retained as a fallback and remains
the wired default.**

**Two geometry facts, verified against real tiles rather than assumed:**
- GLO-30 tiles are **pixel-centre referenced at a half-pixel offset** &mdash;
  N46E007 starts at longitude 6.99986, not 7.0. Each tile's own affine transform
  is read from the file; synthesising one from the tile name would misplace the
  reference by ~15 m, which is silent because the result still looks like a
  plausible DEM.
- **Above 50&deg; of latitude the longitude posting coarsens** (N52E004 is
  2400&times;3600 at 1.5 arc-seconds east-west against 1 arc-second
  north-south). `DEMTile` now carries separate east-west and north-south
  postings, and a scene straddling a band boundary is **refused** rather than
  returned sideways-stretched.

**The result is negative, and the reason is instructive.** Measured on five
georeferenced Sentinel-2 scenes, 2500&times;2500 at 10 m. The harness reproduces
the recorded numbers where they exist (Madrid r = +0.2711 against &sect;4.7.1's
0.2711; Pune |r| = 0.4449 against 0.4449; Zermatt oracle baseline 519.05 m
against &sect;4.6's 519.0 m), so this sits on the same footing as what it is
compared against.

Correlation is the decisive quantity, being invariant under the affine fit
(&sect;4.4):

| Scene | r(depth, SRTM) | r(depth, GLO-30) | change |
|---|---|---|---|
| Zermatt (alpine) | +0.2389 | +0.2380 | &minus;0.0009 |
| Thar (arid, &sect;4.9) | +0.4318 | **+0.4459** | **+0.0141** |
| Madrid (dense urban) | +0.2711 | +0.2677 | &minus;0.0034 |
| Pune (plateau + urban) | &minus;0.4449 | &minus;0.4460 | &minus;0.0011 |
| Mumbai (land only) | +0.1732 | +0.1752 | +0.0020 |

**Scored on a common yardstick** &mdash; both calibrations against GLO-30, the
more accurate reference, which is the one apples-to-apples RMSE comparison
available &mdash; Zermatt is **505.54 m** SRTM-anchored against **505.52 m**
GLO-30-anchored. Two centimetres in five hundred metres.

**Why the structural argument did not survive contact: the two DEMs are very
nearly the same raster at a 30 m posting.**

| Scene | r(SRTM, GLO-30) | RMS difference | mean GLO-30 &minus; SRTM | diff sd as % of terrain signal |
|---|---|---|---|---|
| Zermatt | 0.99951 | 16.31 m | &minus;1.21 m | 3.1% |
| Thar | 0.96874 | 3.32 m | +1.50 m | **25.1%** |
| Madrid | 0.99526 | 4.60 m | **&minus;1.81 m** | 9.7% |
| Pune | 0.99869 | 3.53 m | +1.15 m | 5.2% |
| Mumbai land | 0.99787 | 4.50 m | +1.21 m | 6.5% |

GLO-30 *is* a DSM, but **the DSM-versus-DTM distinction does not survive the
posting.** A 30 m cell averages ~900 m&sup2; of ground, so a building's
contribution is diluted toward the terrain value. Two pieces of evidence that
the residual difference is not a building signal:
1. **The sign is wrong for buildings.** Madrid is the densest urban scene of the
   five and GLO-30 reads **1.81 m *lower*** than SRTM there, while Pune and
   Mumbai read ~1.2 m higher. Dense urban should be the most positive if
   structures drove it. The pattern instead matches the **EGM96 &rarr; EGM2008
   geoid change** (negative over central Spain, positive over western India):
   it is a datum artefact.
2. **The residual spread (3.3&ndash;4.6 m away from the Alps) is the size of the
   LE90 spec difference**, i.e. it reads as a lower noise floor. Real, but
   irrelevant when the bottleneck is r &asymp; 0.24.

**Where GLO-30 does earn its place**: DEM choice matters in proportion to
*DEM error divided by terrain signal*. On Zermatt that ratio is 3%; on Thar,
whose terrain sd is only 11.9 m, it is 25%, and Thar is the one scene where
GLO-30 measurably improves correlation (+0.0141, +3.3% relative).

**DECIDED 2026-09-27: GLO-30 is now the universal default DEM source.** The
reasoning is asymmetric rather than enthusiastic. On high-relief scenes the
swap cannot hurt, because the bottleneck there is Stage 1 and the two DEMs
agree at r &gt; 0.995 anyway; on low-relief scenes it measurably helps; and
**no scene measured in this project favours SRTM as the default.** Given a
free choice between a 4 m LE90 reference and a 16 m one with nothing on the
other side of the ledger, the better-specified product wins by default.
**SRTM is retained, supported and tested as a documented fallback** &mdash;
`SkadiSRTMSource` &mdash; for the case where GLO-30 access fails or a tile is
withheld from the public instance. What has *not* changed is the honest
summary: **do not expect the swap to move the headline numbers, because the
bottleneck is Stage 1, not the DEM.** &sect;4.4's identity predicts Zermatt's RMSE as
519.1 &times; sqrt(1 &minus; 0.2389&sup2;) = 504.1 m; measured 504.80 m. The
"improvement" over the baseline is arithmetic, not skill.

**Separate finding, and it contradicts a shipped default: `prefer_ground=True`
is the worse setting on every scene tested, losing 10 of 10 comparisons.**

| Scene | prefer_ground=True | prefer_ground=False |
|---|---|---|
| Zermatt | 537.59 m (fit rejected &rarr; constant) | **504.80 m** &mdash; beats baseline 519.05 |
| Thar | 15.81 m (fit rejected &rarr; constant) | **10.64 m** &mdash; beats baseline 11.76 |
| Madrid | 44.46 m &mdash; loses to baseline | **41.85 m** &mdash; beats baseline 43.47 |
| Pune | 68.00 m | **64.54 m** (still loses) |
| Mumbai land | 75.01 m | **67.55 m** (still loses) |

Restricting anchors to ground-like pixels discards the anchors carrying the
scale, and on Zermatt, Thar and Pune it pushes the fit into the inverted-fit
guard so it falls back to a constant. **Madrid flips verdict on this knob
alone.**

**DECIDED 2026-09-27: `prefer_ground` now defaults to the inverse of the
source's `is_surface_model` flag rather than to a constant** &mdash; `True` for
SRTM, `False` for GLO-30. A constant was always the wrong shape for this knob:
the ground filter exists to answer the terrain-versus-surface mismatch, so it
belongs on when the DEM is bare terrain and off when the DEM is itself a
surface model and already includes what the depth map sees. An explicit bool
still overrides the derivation, and the decision plus its reason are recorded
in the calibration output (`prefer_ground_reason`). Implemented as
`SRTMCalibrator._ground_preference`. Note that the `prefer_ground=True` Zermatt run measured 537.59 m here
against &sect;4.6's recorded 513.2 m &mdash; same verdict (loses to baseline),
but this run hit the constant fallback where the original did not, because a
slightly different crop draws different anchors. That instability is itself an
argument against the setting.

### 4.9 Stage 1's whole-scene correlation is mostly a planar ramp, and alignment creates it [VERIFIED 2026-09-27]

This came out of sourcing an arid test scene (&sect;5.2) and it reframes how
&sect;4.6 and &sect;4.7.1's headline numbers should be read. **It was found by
looking at the depth map, not by a metric.**

**What the picture shows.** On the Thar scene, the Stage 1 depth map is a nearly
featureless smooth gradient with **visible tile-boundary blocks**, while GLO-30
over the same ground is full of crisp linear dune ridges. The depth map recovers
none of the dune structure. Yet its whole-scene correlation with the DEM is
**+0.4459, the highest of any georeferenced scene tested.** Those two facts
cannot both mean what they appear to.

**Two controls settle it.**

*Albedo control* &mdash; does a plain grey channel predict the DEM as well as
the depth does? (Same class of check as &sect;4.7.1's water-versus-land control.)

| Scene | r(depth, DEM) | r(grey, DEM) | r(depth, grey) | verdict |
|---|---|---|---|---|
| Zermatt | +0.2380 | +0.2173 | +0.1164 | depth barely wins &mdash; **snow/rock albedo tracks elevation, so most of &sect;4.6's +0.24 may be albedo** |
| Thar | +0.4459 | &minus;0.1695 | **+0.0071** | depth wins cleanly; not an albedo artefact |
| Madrid | +0.2677 | &minus;0.1187 | &minus;0.2545 | depth wins |
| Mumbai | +0.2023 | &minus;0.2271 | +0.0338 | **a plain grey channel beats the depth model** |

*Planar-ramp control* &mdash; remove a least-squares plane from both sides and
see what survives:

| Scene | r_raw | r_detrended | retained | plane explains this much of the depth field |
|---|---|---|---|---|
| Zermatt | +0.2375 | +0.2446 | 103% | 4.2% |
| Thar | +0.4458 | +0.2361 | 53% | **84.7%** |
| Madrid | +0.2677 | **&minus;0.2127** | sign flips | **77.3%** |
| Pune | &minus;0.4463 | &minus;0.1038 | 23% | **80.1%** |
| Mumbai | +0.2025 | +0.3074 | 152% | 4.7% |

**On Thar, Madrid and Pune the depth field is 77&ndash;85% a single plane**, and
the whole-scene correlation is largely an artefact of that ramp aligning with
the regional elevation trend. Madrid's positive correlation **reverses sign**
once the ramp is removed: its actual structure is anti-correlated with the
terrain.

**And the ramp is created by the tile-alignment step.**

| Scene | plane fraction, align OFF | align ON | r_detrended OFF | r_detrended ON |
|---|---|---|---|---|
| Zermatt | 0.8% | 4.2% | +0.1076 | **+0.2446** |
| Thar | 42.7% | **84.7%** | +0.2437 | +0.2361 |
| Madrid | 17.6% | **77.3%** | &minus;0.0780 | &minus;0.2127 |
| Pune | 9.9% | **80.1%** | +0.0288 | &minus;0.1038 |
| Mumbai | 2.5% | 4.7% | +0.2016 | **+0.3074** |

**What this does and does not mean.** It does *not* show the offset solve is
wrong. Per-tile normalisation destroys the inter-tile level relationships, and a
real regional trend genuinely cannot appear in the stitched map unless something
restores it &mdash; so manufacturing a ramp may be alignment doing exactly its
job. What it does show is that **the whole-scene |r| metric &sect;4.7.1 selected
on rewards ramp creation and cannot distinguish "recovered the true regional
trend" from "manufactured a trend that happens to correlate."** On the
discriminating (detrended) metric the four-scene picture is mixed rather than the
clean sweep &sect;4.7.1 recorded: Zermatt and Mumbai improve genuinely, Thar
degrades slightly, Madrid and Pune go more negative.

#### 4.9.1 The alignment default, settled on the detrended metric [DECIDED 2026-09-27]

The obvious next step above was taken immediately, bounded to the five scenes
already measured and to the numbers already computed &mdash; no new controls, no
new scenes.

| Scene | detrended r, align OFF | align ON | change in \|r\| |
|---|---|---|---|
| Zermatt | +0.1076 | +0.2446 | **+0.1370** |
| Thar | +0.2437 | +0.2361 | &minus;0.0076 |
| Madrid | &minus;0.0780 | &minus;0.2127 | +0.1347 |
| Pune | +0.0288 | &minus;0.1038 | +0.0750 |
| Mumbai | +0.2016 | +0.3074 | **+0.1058** |
| **mean \|r\|** | **0.1319** | **0.2209** | **+67%** |
| mean signed r | +0.1007 | +0.0943 | &minus;0.0064 |

**DECISION: alignment stays ON.** The detrended metric is precisely the
ramp-immune test &sect;4.9 said was needed, and alignment survives it: on
&sect;4.7.1's own metric (mean \|r\|, now computed after removing the planar
trend from both sides) it improves the aggregate from 0.1319 to 0.2209, a 67%
gain, which is not a toss-up and so does not reach the "default to off when in
doubt" tie-break. The one reading that disagrees &mdash; mean *signed* r, a
&minus;0.0064 dead heat &mdash; does so only because it scores Madrid's and
Pune's deepened anti-correlation as a penalty, and those two scenes produce a
negative fit that this project's inverted-fit guard rejects into a constant
either way, so they change no usable output. Restricting attention to the three
scenes that yield a usable positively-correlated fit under both settings,
alignment wins two (Zermatt +0.1370, Mumbai +0.1058) and loses one negligibly
(Thar &minus;0.0076), a mean gain of +0.0784. That, together with &sect;4.7.1's
independent visual evidence &mdash; the hard straight-edged terraces at tile
boundaries that alignment removes, which no correlation metric was needed to
see and which &sect;4.9 did not invalidate &mdash; is enough for alignment to
have earned its complexity. **&sect;4.7.1's conclusion therefore stands, and now
stands on better footing than the metric it was originally selected with.**

**Corollary for the rubric.** The correlation figures quoted for orbital-scale
scenes in &sect;4.6 and &sect;4.7.1 should be read as *upper bounds* that include
a trend component, not as measures of recovered terrain shape.

### 4.10 Footprint extrusion replaces gradient wall detection [VERIFIED 2026-09-28]

&sect;4.9 established that Stage 1 produces no sharp edges: on scene 01 the
largest height change between two adjacent pixels **anywhere in the raster is
4.3 m** against buildings 12 m tall, and edges ramp over a band 4 px wide at the
median. Gradient-based wall detection was therefore always going to be partial,
and measured so &mdash; scattered fragments along the steepest part of each edge,
with the surrounding ramp interpenetrating and speckling through.

**Footprint extrusion sidesteps it rather than fighting it: shape comes from the
land-cover mask, height from the depth data.** Building-class regions define
footprints, walls rise at footprint boundaries rather than at discontinuities,
and roof height is an upper quantile over the *connected footprint* so a noisy
depth map cannot make a lumpy roof.

One detail that had to be measured rather than assumed: **ground must be sought
past the ramp**. Sampling the cells immediately outside a footprint put a 12 m
block's wall base at 10 m, because those cells are still most of the way up the
building's blurred edge. The search now walks outward a distance set in metres
(`skirtSpan`, default 6 m) and takes a low quantile.

**Roofs keep the photo texture.** They are emitted into the terrain draw group
with real texel-centre UVs; only the vertical faces get the flat wall material,
since a nadir photo contains no facades. A roof drawn in wall colour throws away
the imagery that is the point of the texture.

Measured on scene 01, same camera:

| Mode | walled cells | wall triangles | result |
|---|---|---|---|
| off | 0 | 0 | building edges smear |
| gradient | 4,388 | 14,884 | partial blocks, still smeared |
| **footprint** | **95,226** | **4,460** | one clean flat-topped building |

The cell counts are not comparable as like for like: gradient counts *edge*
cells, footprint counts every cell *inside* a footprint, which is why its wall
triangle count is an order of magnitude lower while covering far more ground.
Only the outline gets vertical faces. For reference, &sect;4.9's mask experiment
measured 361,278 gradient-walled cells unmasked against 31,313 masked, and
footprint extrusion on the same scene class lands at 95,226 cells for 4,460 wall
triangles &mdash; far more building covered, far less geometry spent.

The gradient path is kept behind the "Building edges" control for comparison and
remains the only option where no mask exists.

**Recommended build order for Stage 2 (revised 2026-09-23 after the Tier A verification):** implement Tier C first (nothing to train, gets the whole pipeline demoable day one). Tier A is now a **fine-tuning** job rather than a from-scratch training job, since loadable checkpoints exist &mdash; which materially raises its priority relative to Tier B, because 5.37M parameters warm-started from a trained model is a much smaller commitment than the original plan assumed. Tier B (IM2ELEVATION) remains a useful independent baseline but is no longer the only near-term model-based option. Keep Tier C wired in as an always-available fallback. Before any Tier A fine-tuning, resolve the relative-depth scaling convention (see &sect;4 Tier A, [UNVERIFIED]).

**Noted but not directly usable (no public code found):** *Depth2Elevation: Scale Modulation With Depth Anything Model for Single-View Remote Sensing Image Height Estimation*, Hong, Wu, Xu, Zhao. IEEE TGRS 2025. Conceptually the closest published method to this project's exact approach (also modulates Depth Anything directly for elevation), useful reading for architecture ideas, but no public repository was found during research, so do not plan around reusing its code or weights.

### Stage 3 &mdash; 3D Reconstruction and Visualization: not a "pretrained model" question

This stage is geometry and rendering engineering, not learned inference; there is no model to download here.

**Core technique:** heightmap-displaced mesh with the original RGB image as texture.
1. Build a flat plane mesh subdivided to match (or a reasonable downsample of) the elevation raster's resolution.
2. Displace each vertex vertically by its corresponding DSM/rDSM value.
3. UV-map the original RGB image onto the same mesh as a texture.
4. Add free-roaming camera controls (first-person and/or orbit) for flythrough navigation.

**Reference implementation to study or reuse (Three.js, matches this exact technique, already builds satellite-textured terrain from DEM data):** `https://github.com/w3reality/three-geo` (live demo: `https://w3reality.github.io/three-geo/`)

**Stretch-goal reference for higher mesh fidelity (research code, more sophisticated joint 2D-3D reconstruction, no confirmed public pretrained weights, budget as reimplementation effort not a download):** *TerrainMesh: Metric-Semantic Terrain Reconstruction from Aerial Images Using Joint 2D-3D Learning*, IEEE T-RO 2024. Paper: `https://arxiv.org/abs/2204.10993`

**Engine recommendation:** Three.js is the pragmatic default for a hackathon: satisfies "standalone deployable application" (a zipped web build runs offline or hosts with one click), matches the three-geo reference, and removes install friction for judges. Babylon.js and Unity remain valid alternatives (see trade-off table in prior project discussion) if the team has strong existing skills there or specifically wants a packaged desktop/mobile app.

---

## 5. Datasets

**Status change (2026-09-23): the SIH organizers have provided GAMUS as the project
dataset. GAMUS supersedes DFC2019-Track1 as the primary training/validation source.**
DFC2019 is retained below as a secondary/comparison set, not as the main target.

| Dataset | Role | Access |
|---|---|---|
| **GAMUS** | **Primary.** Organizer-*recommended* (their README names it explicitly), so it is the closest available proxy to the final ISRO evaluation imagery. Train/validate Stage 2 here; compute the rubric's RMSE/MAE/correlation on its splits. | `https://huggingface.co/datasets/earthflow/GAMUS` (CC-BY-4.0, no registration) |
| Organizer repo | **Not a data source.** README only (2 commits, 4.6 KB, no imagery). Confirms GAMUS and permits any open-source alternative that supports relative-depth training *and* metric scale calibration. | `https://github.com/IMG-PROCESS-SAC/SIH-DepthWizard-2026` |
| **Copernicus DEM GLO-30** | **Preferred coarse elevation source** for Stage 2 Tier C anchoring on low-relief scenes. 30 m DSM, &lt;4 m absolute vertical (LE90), datum EGM2008. Evaluated in &sect;4.8. | AWS Open Data `s3://copernicus-dem-30m`, **anonymous HTTPS, no account** (verified). Mirrored on Planetary Computer and GEE `COPERNICUS/DEM/GLO30`. |
| **SRTM 30 m global DEM** | Coarse elevation source for Stage 2 Tier C anchoring; retained as the fallback and still the wired default. ~16 m LE90, bare terrain, datum EGM96. | Skadi/`elevation-tiles-prod`, **no key** (what the code uses); also USGS EarthExplorer `https://earthexplorer.usgs.gov/`; OpenTopography `https://opentopography.org/` (needs an API key); GEE `USGS/SRTMGL1_003` |
| DFC2019-Track1 | **Secondary.** Now a comparison/robustness set rather than the primary benchmark. Still the only WorldView-3 *satellite* source on hand, which is why it is worth keeping (see the domain-gap caveat below). Its **test set is not publicly accessible** (noted in the GAMUS paper), which undercuts the original plan to hold out a DFC2019 split. | IEEE DataPort, DOI 10.21227/c6tm-vw12 (free registration) |
| Bhuvan (ISRO geoportal, incl. CartoDEM) | India-specific elevation product, possibly closer to the final ISRO sensor characteristics | `https://bhuvan.nrsc.gov.in/` |

### 5.1 GAMUS specifics

Paper: *GAMUS: A Geometry-aware Multi-modal Semantic Segmentation Benchmark for
Remote Sensing Data*, `https://arxiv.org/abs/2305.14914`. Official loader:
`https://github.com/EarthNets/RSI-MMSegmentation` (file `gamus_dataset.py`).

**[VERIFIED — from the paper]**
- 11,507 tiles at 1024x1024, from five cities: Oklahoma, Washington DC,
  Philadelphia, Jacksonville, New York City.
- Split 6,304 train / 1,059 val / 4,144 test.
- **GSD 0.33 m/px.** (An earlier secondary-source figure of ~0.5 m/px was wrong;
  the paper states 0.33 m.)
- Aerial orthophoto derived from open data sources — **not satellite**.
- Co-registered RGB + nDSM + pixel-wise semantic labels, six classes:
  ground, low-vegetation, building, water, road, tree.
- nDSM provenance: LiDAR point clouds denoised; rasterized to DSM (all points)
  and DTM (ground points only); **nDSM = DSM - DTM**.
- Licence CC-BY-4.0, no registration (confirmed: files download unauthenticated).

**[VERIFIED — from the actual HuggingFace files, 2026-09-23; these override the
paper and the dataset card where they disagree]**
- **Format is HDF5, not an image folder.** The HF card's `format:imagefolder`
  tag is wrong. Each tile is a `.h5` file holding a single dataset named
  `image`, uncompressed, unchunked, with **no HDF5 attributes**.
- Layout is three parallel directories: `images/`, `heights/`, `classes/`, each
  split into `train/`, `val/`, `test/`.
- Array shapes and dtypes: RGB `(1024, 1024, 3) uint8`; AGL `(1024, 1024)
  float32`; CLS `(1024, 1024)` — **dtype is inconsistent across cities**:
  `float32` for DC, `uint8` for NYC and PHL. Any loader must cast, not assume.
- **Filename convention is inconsistent**: DC and PHL use `*_RGB.h5`, NYC uses
  `*_IMG.h5`. Height and class files are `*_AGL.h5` / `*_CLS.h5` everywhere.
- **No georeferencing of any kind** — no CRS, no affine transform, no attrs.
  Tiles are plain rasters. For our pipeline this means GAMUS exercises the
  **non-georeferenced branch only**; Stage 2's absolute-height path cannot be
  validated on GAMUS without externally supplied georeferencing.
- **Label encoding: values 0-6, where 1-6 are the paper's six classes in the
  order listed and 0 is unlabeled/ignore.** Established empirically by mean
  nDSM height per label across sampled tiles (1=ground 0.17 m, 2=low-veg
  0.18 m, 3=building 6.72 m, 4=water -3.81 m, 5=road 2.31 m, 6=tree 16.69 m).
  The 0-based alternative is ruled out: it would put "building" at 0.18 m.
- nDSM units are **metres above ground**, float32, observed range about -5 to
  +51 m on sampled tiles.
- **There is no nodata sentinel.** No NaN, no -9999. Ground reads as ~0, so
  "no data" and "true ground level" are not distinguishable in the AGL raster.
- **[VERIFIED, 36 tiles measured, 12 per city] The three cities use three
  DIFFERENT nDSM conventions. This is a validation-design problem, not a
  curiosity.** The original guess that "PHL is clipped at 0 and DC/NYC are not"
  was too simple:
  - **DC:** tile minima are *only ever* exactly `0.000` or exactly `-5.000`.
    5 of 12 tiles hit the `-5.000` floor, and in `DC_45_21` **80.94% of pixels
    sit at exactly -5.000**. A single value covering four-fifths of a tile is
    the signature of a **fill value, not terrain**.
  - **NYC:** every tile has negatives, with arbitrary fractional minima
    (-0.235 to -3.624) and **0% of pixels at any common floor** — consistent
    with unclipped LiDAR noise around ground level.
  - **PHL:** **no negatives in any of 12 tiles**, and 10 of 12 are *strictly
    positive with no exact zeros at all*. A simple clip at zero would produce a
    spike of exact zeros, and that spike is absent — so PHL is not merely
    clipped, it was processed differently.
  - **[UNVERIFIED]** That DC's `-5.000` is a fill/nodata value rather than real
    sub-grade terrain. The statistics strongly suggest it; the dataset
    documents nothing either way.
  - **Consequence for the harness:** a single pooled RMSE over DC+NYC+PHL
    averages three conventions, and including DC's `-5.000` pixels as real
    terrain would corrupt it outright. Per-city metrics are **not directly
    comparable** until this is resolved. `tools/gamus_convert.py` records
    `has_negative_values` and an `ndsm_floor` block per tile so the harness can
    mask and stratify on it.

**[DISCREPANCY — VERIFIED, unresolved cause]**
The HuggingFace copy matches **neither** the paper nor its own dataset card:

| Source | Tiles | Train | Val | Test | Cities |
|---|---|---|---|---|---|
| Paper | 11,507 | 6,304 | 1,059 | 4,144 | OKC, DC, PHL, JAX, NYC |
| HF dataset card | ~5,900 | 1.2k | 1.6k | 3.1k | — |
| **Actual HF repo (file count)** | **8,724** | **5,004** | **859** | **2,861** | **DC, NYC, PHL only** |

- The HF card's row counts are auto-generated and simply wrong (its split
  proportions are inverted relative to the paper).
- The actual repo is **missing Oklahoma and Jacksonville entirely** — 2,783
  tiles fewer than the paper.
- Per-city file counts: train DC 1,439 / NYC 1,167 / PHL 2,398; val DC 359 /
  PHL 500 (**no NYC in val**); test DC 361 / NYC 1,000 / PHL 1,500.
- Total size ~80 GB (images 27.5 GB, heights 36.6 GB, classes 16.0 GB), which
  *does* match the card's 80 GB figure.

**[UNVERIFIED — hypothesis, do not repeat as fact]** Jacksonville and Omaha are
precisely the two DFC2019 cities, so the omission may be a licensing
restriction inherited from DFC2019 rather than an upload error. Not confirmed
with the authors.

**[TO BE CONFIRMED]**
- Whether a nodata sentinel exists anywhere in the full dataset (only 6 tiles
  inspected).
- Whether class 5 (road) really averages 2.31 m; that is higher than expected
  for road surface and may be a small-sample artifact.
- Whether the organizers intend the paper's 5-city split or the actual 3-city
  HF contents to be the evaluation basis. **Worth asking them directly** — it
  changes the reported split sizes in our writeup.

**Suggested split:** use the GAMUS `train`/`val` directories as provided for
Stage 2 training and model selection, and reserve `test` for the final reported
numbers. Keep DFC2019 as an out-of-domain robustness check (satellite vs
aerial), not as the headline benchmark. Reserve any real ISRO imagery for
domain-specific fine-tuning and the final demo.

### 5.2 Land-cover coverage against the rubric, and the arid scene [2026-09-27]

The rubric names **urban, sparse, hilly and forested** stability explicitly, so
what is and is not covered needs to be visible rather than inferred.

| Rubric class | Covered by | Status |
|---|---|---|
| Urban | GAMUS (DC/NYC/PHL), Madrid, Mumbai, Pune | Measured, &sect;4.2 and &sect;4.8 |
| Hilly / mountainous | Zermatt (Alps, ~2200 m relief) | Measured, &sect;4.6 and &sect;4.8 |
| **Sparse / arid** | **Thar, Rajasthan** &mdash; added this session | Measured, &sect;4.8 and &sect;4.9 |
| Forested | **nothing adequate** | GAMUS tree labels are US city trees, not canopy. Still open; GEDI work depends on Earthdata credentials and is not started. |

**The arid scene.** Sentinel-2 L2A `S2C_42RYR_20260906_0_L2A`, **0.0002% cloud**,
windowed to 2500&times;2500 px at 10 m/px, EPSG:32642, 71.3711&ndash;71.6290&deg;E
/ 27.3895&ndash;27.6104&deg;N &mdash; Thar desert between Jaisalmer and Bikaner.
Chosen for the ISRO context and matched to the existing scenes' tile and
resolution setup. The imagery is arid scrubland with dune fields, scattered
agriculture and a dry drainage line, not pure dune sea. Terrain sd is only
**11.9 m** across 25 km, making it by far the lowest-relief scene on hand.

**Headline: Tier C's best scene of the five, and its most misleading one.**
- It has the **highest whole-scene correlation** measured on any georeferenced
  scene (+0.4459 against GLO-30) and the **largest relative gain over the oracle
  constant baseline** (10.64 m against 11.76 m, a 9.5% improvement; Zermatt
  manages 2.7% and Madrid 3.7%).
- It is the only scene where **all nine tiles agree in sign** (per-tile r
  +0.15 to +0.41). Zermatt and Pune each have four of nine tiles inverted.
- It is the scene where **GLO-30 beats SRTM by the widest margin** (+0.0141 in
  r), for the reason &sect;4.8 gives: DEM error matters in proportion to terrain
  signal, and here that ratio is 25% rather than Zermatt's 3%.

**Does the depth model behave differently on low-texture repetitive terrain?
Yes, and the honest answer is worse, not better, despite the numbers above.**
- **Measured texture is the lowest of the five scenes** (local-contrast sd 200.4
  against 317&ndash;436 elsewhere), so "low texture" is quantified, not asserted.
- **The per-tile depth spread is correspondingly compressed** (mean tile sd 25.97
  against 33&ndash;38 on the urban and alpine scenes). The model returns a
  flatter field when there is less to grip on.
- **The tile offsets exceed the within-tile variation** (mean |offset| 37.17
  against tile sd 25.97). The raw tiles disagreed about their own level by more
  than their own internal spread, so the global offset solve is doing more of
  the work here than on any other scene &mdash; the regime where it is most
  load-bearing and a mistake would be most damaging.
- **And looking at it settles the matter: the depth map is a nearly featureless
  ramp with visible tile-boundary blocks, recovering none of the dune ridges
  that GLO-30 resolves sharply over the same ground.** 84.7% of the depth
  field's variance is a single plane. See &sect;4.9 for the controls; the
  correlation is a trend artefact, not recovered dune structure.

**What it is genuinely good for.** The albedo control is clean here in a way it
is not elsewhere: r(depth, grey) = **+0.0071**, so whatever Stage 1 produced on
this scene is not tracking sand-versus-rock brightness, unlike Zermatt where
snow/rock albedo alone scores +0.2173. And the detrended correlation, +0.2361,
is genuine if modest. So the scene is a fair sparse/arid data point for the
rubric &mdash; it just must be presented as "a regional trend recovered, dune
structure not" rather than as the best result in the table.

---

### 5.3 No permissively-licensed pretrained aerial segmentation model exists [VERIFIED 2026-09-28]

Stage 3's wall extrusion needs a land-cover mask: buildings get extruded,
canopy stays rounded, water stays flat (&sect;4.10). The intended source was
**GeoSeg / UNetFormer with LoveDA weights**. It is not usable, and the search
for a substitute failed on licensing rather than on quality. Recording it
because it is the justification for training our own head.

**GeoSeg publishes no trained LoveDA segmentation weights.** The repository's
README carries exactly two weights links, both under the heading *"Pretrained
Weights of Backbones"*: a Google Drive folder holding `rest_lite.pth` and
`stseg_{base,small,tiny}.pth`, and a Baidu Disk mirror. Those are encoders, and
not even the `swsl_resnet18` that the LoveDA config actually uses &mdash; that
one is pulled from timm at runtime. The README's LoveDA entry links to a CodaLab
*competition*, not a checkpoint; its reported mIoU figures are reproduction
results. Obtaining a LoveDA-trained UNetFormer means downloading LoveDA
(registration) and training 30 epochs.

**The code is GPL-3.0**, which matters more than it first appears. Using it
locally imposes nothing, but *distributing* a work that incorporates it obliges
the whole thing to be GPL-3.0. Cloned to `external/geoseg` (gitignored, nothing
added to `requirements.txt`, never imported into `src/`), following the
RDAH-Net precedent, so that obligation never triggers. Audited before execution:
no `urllib`/`requests`/`wget`, no `subprocess`, no `os.system`, no `eval`/`exec`,
no `pickle.load`.

**LoveDA itself is CC BY-NC-SA 4.0**, stating that images and annotations *"can
be used for academic purposes only, but any commercial use is prohibited"*.
Weights trained on it inherit that character. Acceptable for a student
submission with attribution; it must not be presented otherwise.

**Substitutes on HuggingFace were checked and rejected:**

| Model | Licence | Format | Verdict |
|---|---|---|---|
| `wu-pr-gw/segformer-b2-finetuned-with-LoveDA` | **none stated** | pickle | 2067 downloads, no model card |
| `geobase/building-footprint-segmentation` | **none stated** | pickle | |
| `keremberke/yolov8m-building-segmentation` | **none stated** | pickle | 1676 downloads |
| `lightning-uq-box/loveda_det_resnet18` | MIT | pickle | 0 downloads, unvetted |
| `torchgeo/umbra_gec_unet_effb4_openearthmap_sar` | CC-BY-4.0 | pickle | **SAR**, wrong modality |

**An unlicensed upload is worse than an academic-use-only one, not better:**
there is no grant of rights at all, the provenance is anonymous, and
`pytorch_model.bin` is a pickle that executes arbitrary code on load. Taking one
would have contradicted the standard applied everywhere else in this project.
TorchGeo publishes *backbones* rather than segmentation decoders, so it does not
close the gap either.

**Decision: train a segmentation head on GAMUS's own labels** (&sect;5.4).
GAMUS is CC-BY-4.0 and already in use, its six classes map onto the renderer's
needs with no cross-dataset guesswork, it is domain-matched to the evaluation
imagery, and &mdash; the deciding point &mdash; a trained model works on
arbitrary uploaded imagery, which ground-truth labels never can.

---

### 5.4 A segmentation head trained on GAMUS, and the resolution wall it hits [VERIFIED 2026-09-28]

Built because &sect;5.3 found nothing usable to download. The deciding argument
was not licensing but capability: **ground-truth labels only work on tiles we
already hold, and a trained model works on arbitrary uploaded imagery**, which
is what an ISRO evaluation actually is.

**Architecture, deliberately small.** A three-layer conv head over a **frozen**
Depth Anything V2 **Small** encoder. Nothing new is downloaded, the offline demo
path is untouched, and DAv2's pretraining has already adapted DINOv2 to overhead
imagery. Small rather than Large on purpose: Small is Apache-2.0 where Base and
Large are CC-BY-NC-4.0, and reintroducing a non-commercial dependency for a few
points of accuracy would have undone the whole point of &sect;5.3. Features are
cached once per tile, so training is minutes rather than hours.

**Data:** 139 train / 38 val tiles drawn from the frozen splits in
`configs/eval_splits.json`, honouring their recorded exclusions, stratified by
city. GAMUS labels are 1-indexed with 0 = unlabeled; class 0 is excluded from
the loss. 20 epochs, about 3 minutes on an M4.

**In-domain accuracy, held-out val:**

| Class | IoU | What the renderer does |
|---|---|---|
| **building** | **0.77** | extrude walls at the footprint |
| **tree** | **0.66** | no walls, keep rounded |
| road | 0.62 | flat |
| low-vegetation | 0.58 | flat |
| **water** | **0.48** | flat |
| ground | 0.45 | flat |

Overall accuracy 0.765, mIoU 0.592. **The three classes that drive rendering are
the three best**, which is the bar that was aimed at. Ground and low-vegetation
are weakest and it does not matter: both mean "flatten", so confusing them
changes nothing that is drawn.

#### The resolution wall, which is the important finding

Run on a real 10 m/px Sentinel-2 scene of Madrid, **the model collapses**: it
labels the dense urban core as tree, scatters building blobs over open
countryside, and misses the motorway network entirely (road 2.0%, tree 60.5%).

Degrading a labelled GAMUS tile to simulate coarser sensors locates the break
precisely:

| Ground sample distance | pixel agreement | **building IoU** | tree IoU |
|---|---|---|---|
| 0.33 m (native) | 0.664 | **0.593** | 0.686 |
| 0.66 m | 0.666 | **0.597** | 0.689 |
| 1.32 m | 0.661 | **0.587** | 0.688 |
| 2.64 m | 0.654 | **0.538** | 0.682 |
| 5.28 m | 0.588 | **0.381** | 0.632 |
| 9.90 m | 0.437 | **0.023** | 0.506 |

**Building detection is flat to about 2.6 m/px and dead by 10 m**, where a
building spans one to three pixels. This is not a tuning problem; the features
are not in the image. Tree survives better because canopy texture persists at
coarse scales while building geometry does not.

**So the renderer refuses to segment above 2.5 m/px** and says why on screen
(`webapp.segmentation.MAX_PIXEL_SIZE_M`). It is worth more for a system to state
its own operating envelope than to return confident nonsense. This splits the
prepared scenes: 01, 04 and 05 (GAMUS, 0.33 m) get masks; 02 Zermatt, 03 Madrid
and the Thar/Pune/Mumbai test scenes (10 m) do not, and render exactly as they
did before.

**For the submission:** whether this helps on ISRO's own imagery depends
entirely on their ground sample distance. Cartosat-2 (~0.65 m) or WorldView sits
comfortably inside the working range. Sentinel-2-class imagery does not.

#### Known limitation, recorded and not chased

The head predicts on a 37&times;37 grid upsampled to full resolution: about 9 m
of ground per prediction cell at 0.33 m/px. **Individual suburban houses are
smaller than one prediction cell and merge into blocks.** City blocks come out
right; individual houses do not. Finer inference windows would fix it at
proportional cost, and were left alone deliberately &mdash; the renderer needs to
know *where a building is*, not its exact outline.

---

## 6. Full Reading List (all papers, status noted)

| Paper | Role in this project | Status |
|---|---|---|
| **GAMUS (arXiv 2305.14914)** | **Primary dataset: RGB + nDSM + semantic labels; defines our Stage 2 train/val/test basis** | **Organizer-provided, CC-BY-4.0, no registration.** `https://arxiv.org/abs/2305.14914` (data: `https://huggingface.co/datasets/earthflow/GAMUS`; loader: `https://github.com/EarthNets/RSI-MMSegmentation`) |
| Depth Anything V2 (NeurIPS 2024) | Stage 1 backbone | **Pretrained, load-bearing, use directly.** `https://arxiv.org/abs/2406.09414` |
| RDAH-Net (*Remote Sensing* 2026, 18(7), 1024) | Stage 2 Tier A architecture **and now a usable warm start** | **Verified 2026-09-23: working code + three loadable pretrained checkpoints (MIT).** Out-of-domain for GAMUS, so fine-tune rather than ship as-is. Code `https://github.com/Elenairene/RDAH-Net`, weights `https://doi.org/10.6084/m9.figshare.31986864` |
| IM2ELEVATION (*Remote Sensing* 2020) | Stage 2 Tier B, immediate baseline | **Pretrained weights confirmed available.** `https://www.mdpi.com/2072-4292/12/17/2719` (code+weights: `https://github.com/speed8928/IMELE`) |
| RGB-to-DEM via pix2pix (*Remote Sensing* 2020) | End-to-end alternative baseline, useful sanity check against the two-stage design | `https://www.mdpi.com/2072-4292/12/12/2002` |
| TerrainMesh (IEEE T-RO 2024) | Stage 3 stretch-goal mesh reconstruction reference | `https://arxiv.org/abs/2204.10993` |
| three-geo (library, not a paper) | Stage 3 working reference implementation | `https://github.com/w3reality/three-geo` |
| IM2HEIGHT (2018, arXiv:1802.10249) | Historical baseline, pre-foundation-model, fully residual conv-deconv network | No confirmed public pretrained weights found |
| IMG2DSM (2018) | Historical baseline, early conditional-GAN approach | Original IEEE Xplore paper only |
| Depth2Elevation (IEEE TGRS 2025) | Closest conceptual match to this project's approach; scale-modulates Depth Anything directly | No public code found; reading reference only |
| Encoder-decoder height estimation (ISPRS Journal 2019) | Background on loss functions/evaluation conventions in this subfield | DOI 10.1016/j.isprsjprs.2019.01.013 |
| IMG2HEIGHT (2023) | Later refinement in the IM2HEIGHT lineage | DOI 10.1080/01431161.2023.2251185 |
| Contrastive multi-scale refinement network (2023, arXiv:2006.02801) | Alternative pretraining strategy, conceptually adjacent | Background reading only |
| Training-free Depth-Anything-to-height (ISPRS Archives 2025) | Direct design reference for Stage 2 Tier C; not in original organizer list, found during research | `https://isprs-archives.copernicus.org/articles/XLVIII-1-W5-2025/7/2025/` |

---

## 7. System Requirements

**Hardware**
- Depth Anything V2 inference (Small/Base): 8 GB RAM, CPU-feasible, seconds per tile; any CUDA GPU with 6+ GB VRAM makes it near-instant.
- Depth Anything V2 Large + Stage 2 Tier A **fine-tuning** (no longer from scratch, see &sect;4): NVIDIA GPU, ideally 16+ GB VRAM (RTX 3080/4080 class or a cloud equivalent; the RDAH-Net authors themselves trained on a single RTX 4080). Fine-tuning 5.37M parameters from their checkpoints is substantially cheaper than the from-scratch budget originally planned here.
- 3D visualization: any WebGL-capable browser; a discrete GPU helps for large/high-res terrain tiles.

**Core software stack**
- Python 3.10+, PyTorch, Hugging Face `transformers`
- Geospatial I/O: GDAL, `rasterio` (georeferencing checks, reprojection). **`pyproj` is not used and not installed** &mdash; rasterio's bundled PROJ covers everything Stage 1 and Stage 2 need, and an earlier attempt to use pyproj for pixel-size derivation silently returned `None` because of it.
- Numerical: NumPy, SciPy (Tier C regression fitting)
- Mesh export: `trimesh` or a custom heightmap-to-glTF exporter
- Visualization: Three.js + OrbitControls/PointerLockControls (or Babylon.js/Unity per the trade-off discussion)
- Backend/glue: FastAPI or Flask, to accept an uploaded image and return depth/DSM/mesh data to the front end
- Optional: `elevation` Python package (SRTM tile download/clip) or Earth Engine Python API

**Formats**
- Input: PNG, JPG (non-georeferenced), GeoTIFF (georeferenced) &mdash; explicitly required by the problem statement.
- Output DSM: GeoTIFF (a "standard geospatial format" carrying both the elevation grid and CRS, readable by QGIS/ArcGIS/GDAL-based evaluator tooling).

---

## 8. Evaluation Rubric Mapping (keep visible during development)

| Rubric item (50% each) | Graded stage | What to actually produce |
|---|---|---|
| DSM accuracy & validation (RMSE, MAE, correlation; stability across urban/sparse/hilly/forested) | Stage 2 output | Train/select on the GAMUS `train`/`val` splits, report on its held-out `test` split. **GAMUS ships pixel-wise semantic labels, so the rubric's "broken out by land-cover type" requirement can be satisfied directly** &mdash; stratify RMSE/MAE/correlation by GAMUS class (ground / low-vegetation / building / water / road / tree) rather than hand-labelling scenes. Two things this does *not* solve: GAMUS is nDSM (height above ground) while the rubric asks for DSM, and its tree class is US city trees, not dense canopy &mdash; see &sect;9. |
| Rendering quality & UX (projection accuracy, visual fidelity, navigability, interface intuitiveness, software stability, standalone deployment) | Stage 3 | Pixel-accurate texture-to-mesh alignment at seams, smooth frame rate on a mid-range laptop during flythrough, discoverable controls without instructions, runs from a single build artifact (zipped web bundle or installer) with no evaluator setup required. |

The two halves are weighted equally; do not let Stage 2 model accuracy work crowd out Stage 3 polish, or vice versa.

---

## 9. Known Risks and Honest Caveats (surface these in documentation, not just here)

- **DEM-anchored calibration (Tier C) has a hard ceiling at the reference DEM's own vertical accuracy** &mdash; ~16 m for SRTM, &lt;4 m (LE90) for the GLO-30 default. Do not imply sub-metre accuracy from this path in documentation or demo claims, and **do not present the DEM's ceiling as the project's achieved accuracy**: it is the reference's specification, and on every scene measured the binding constraint was Stage 1's correlation instead.
- **GAMUS is AERIAL orthophoto at 0.33 m/px, not satellite.** The final ISRO evaluation uses genuine satellite optical imagery. DFC2019 (WorldView-3, ~30 cm) is arguably closer to the evaluation domain despite being the superseded dataset. GAMUS wins on accessibility, scale, organizer endorsement and free land-cover labels, but **the aerial-vs-satellite domain gap is real and must appear in our documentation and results discussion, not be quietly dropped.** Viewing geometry, atmospheric effects and sensor MTF all differ.
- **GAMUS ground truth is nDSM (height above ground); the problem statement asks for DSM (height above datum).** These are not the same quantity: nDSM = DSM - DTM. Do not let the two terms blur in code, variable names, metadata or writeups. A model trained to predict nDSM does not output a DSM, and reporting one as the other would be a straightforward correctness error.
- **GAMUS carries no georeferencing at all** (verified from the files), so it cannot exercise the **DEM-anchoring** route, which needs a CRS to locate the overlapping tile. ~~Stage 2's absolute metric path cannot be evaluated on GAMUS without externally supplied georeferencing.~~ **Corrected 2026-09-27: that was wrong and contradicted &sect;4.2 in this same document.** GCP anchoring never inspects a CRS, so the absolute metric path *is* evaluated on GAMUS and always has been &mdash; every metre-valued number in &sect;4.2 came from non-georeferenced GAMUS tiles. What GAMUS cannot validate is the DEM route specifically. See the corrected two-gate diagram in &sect;3.
- **The GAMUS HuggingFace copy disagrees with its own paper** on tile count, split sizes and city coverage (see &sect;5.1). Any number we publish must be computed from the files we actually used, never quoted from the paper.
- **DFC2019's test set is not publicly accessible** (noted in the GAMUS paper), which weakens the original plan to hold out a DFC2019 split for testing.
- **GAMUS's tree and low-vegetation classes only partially address the rubric's forested-stability requirement.** These are US city trees in urban and suburban tiles, not dense forest canopy. Having the labels lets us *measure* performance over vegetation, a real improvement over DFC2019 &mdash; but **do not claim this closes the forest gap.**
- **[QUANTIFIED 2026-09-24] The leaf-off canopy limitation is now measured, not hypothesised.** Across the 45-tile val sample, Stage 1's correlation with the reference nDSM falls with tree cover (**r = &minus;0.376** against tree fraction) and rises with built-up area (**r = +0.486** against building fraction), while showing **no relationship with scene relief** (+0.032). The best tile is 61% building / 0% tree at **r = 0.941**; the worst are canopy-dominated at **r &asymp; 0.005**. 29% of val tiles fall below r = 0.2 and 9% are negative. Since correlation is invariant under Tier C's affine fit (&sect;4.4), this is a Stage 1 ceiling and no amount of calibration work moves it. A single overhead photo carries little height information over dense canopy &mdash; this is the rubric's forested-stability risk, with numbers attached.
- **[OBSERVED 2026-09-23, on real GAMUS tiles] Stage 1 systematically under-ranks trees relative to the GAMUS nDSM.** Running Depth Anything V2 Large on DC/NYC/PHL tiles and comparing mean relative depth per GAMUS class: on two of three tiles the nDSM ranks *tree* as the tallest class while Stage 1 ranks *building* tallest. Buildings themselves come out well — coherent raised footprints with clean edges. Part of the cause is visible in the imagery: the DC tiles are **leaf-off** (bare winter deciduous), so the RGB shows ground through bare branches while the LiDAR nDSM still records ~21 m of canopy structure. A monocular model cannot recover height that is not visible in the image. **Implication: the RGB and LiDAR acquisitions are co-registered spatially but not necessarily seasonally**, and vegetation error on GAMUS will partly reflect that mismatch rather than model quality alone. Check acquisition dates before attributing vegetation error to the method.
- **RDAH-Net (Tier A) is extremely recent (March 2026) and validated on only three datasets, two of them self-constructed and unreleased.** Treat it as a strong architectural inspiration, not a proven-in-general benchmark; your own DFC2019/ISRO validation numbers are what actually matter for scoring.
- **Vegetation/dense forest is a known weak point** for every method discussed here. GAMUS provides tree/low-vegetation labels so the weakness can at least be quantified per-class, but its imagery is still urban/suburban. The rubric explicitly asks about forested-landscape stability, so a genuine dense-canopy test case still needs sourcing; it is not an assumption of generalization we can make.
- **The non-georeferenced branch cannot be validated in absolute terms**, only internal ordering consistency. Do not let the demo imply metric accuracy for imagery that was never given real-world scale.
- ~~Confirm the RDAH-Net GitHub repo's actual contents before relying on it.~~ **Resolved 2026-09-23:** the repo contains real, complete code and the Figshare checkpoints load cleanly (&sect;4 Tier A). The remaining risk is different and narrower: **the checkpoints are out-of-domain for GAMUS and the depth-branch scaling convention is undocumented**, so a number produced by loading them unmodified would be meaningless.
- **[VERIFIED 2026-09-27] Whole-scene correlation against a DEM is not a measure of recovered terrain shape.** On three of five georeferenced scenes the Stage 1 depth field is 77&ndash;85% a single planar ramp, and the correlation largely reflects that ramp aligning with the regional elevation trend. Madrid's correlation **reverses sign** once the plane is removed. Any correlation quoted for an orbital-scale scene must be treated as an upper bound that includes a trend component, and should be accompanied by the detrended figure. See &sect;4.9.
- **[VERIFIED 2026-09-27] On two scenes a trivial image statistic matches or beats the depth model.** A plain grey channel scores r = &minus;0.2271 against the DEM on Mumbai, beating the depth map's +0.2023; on Zermatt grey scores +0.2173 against depth's +0.2380, so most of &sect;4.6's headline +0.24 may be snow/rock albedo rather than geometry. **Run the albedo control before presenting any correlation as a depth result.** The arid Thar scene passes this control cleanly (r(depth, grey) = +0.0071) and is the better scene to present. See &sect;4.9.
- **[RESOLVED 2026-09-27] The tile-alignment default was selected on a metric that rewards ramp creation, and has now been re-checked on one that does not.** Alignment raises the planar fraction of the depth field from 10&ndash;18% to 77&ndash;80% on Pune and Madrid, so &sect;4.7.1's raw whole-scene \|r\| overstated its case. Re-scored detrended across all five scenes it still wins, 0.2209 against 0.1319 mean \|r\|, and **stays on by default** (&sect;4.9.1). Quote &sect;4.9.1's numbers, not &sect;4.7.1's, when the question is whether alignment helps.
- **Copernicus GLO-30 is the default DEM source since 2026-09-27, but it does not lift the Tier C accuracy ceiling in practice, despite a &lt;4 m LE90 specification against SRTM's ~16 m.** At a 30 m posting the two DEMs agree at r = 0.968&ndash;0.9995, so swapping them changes calibrated RMSE by ~0.004% on Zermatt. **Do not present the GLO-30 ceiling as the project's achieved accuracy**; it is the reference's ceiling, and the binding constraint is Stage 1's correlation. The UI must keep showing whichever ceiling applies beside any DEM-anchored number, together with the DEM's provenance and datum. See &sect;4.8.
- **The two shipped DEMs use different vertical datums** &mdash; SRTM is EGM96, GLO-30 is EGM2008 &mdash; and calibrated heights inherit whichever one was used. The observed mean offset between them (&minus;1.81 m over Madrid, +1.2 m over western India) is mostly this, not a real difference in what they measure. Heights from the two sources are not interchangeable at the metre level and the datum must travel with the number.
- **[RESOLVED 2026-09-27] `prefer_ground` no longer defaults to a constant.** It was `True` everywhere and was the worse setting on all five georeferenced scenes, losing 10 of 10 comparisons and flipping Madrid's beat-the-baseline verdict on its own. It now derives from the source: on for a bare-terrain DEM, off for a surface DEM, which is the mismatch it was designed to answer (&sect;4.8). An explicit bool still overrides it, and the derivation's reason travels in the calibration output.
- **Sparse/arid is now covered (&sect;5.2) and forested is still not.** Of the rubric's four named landscape types, urban, hilly and sparse have measured numbers; forested has none, and the GAMUS tree labels do not close it. This is the remaining coverage gap and it is the one the rubric asks about most pointedly.
- Re-check current license terms on any model card (Depth Anything V2, IM2ELEVATION) before final submission; terms can change.

---

## 10. Current Project Status / Next Actions

*(Update this section as the build progresses so it stays useful as project memory.)*

- [x] Stage 1: Depth Anything V2 wired up — CLI, tiling + feathered stitching, GeoTIFF
      CRS passthrough, reproducibility sidecar, 146 tests. Matches CLAUDE.md's status.
      Caveat: not yet validated on real sample tiles — `sample_data/` is still empty,
      so the end-to-end check runs against synthetic imagery.
- [x] Stage 2 Tier C **GCP anchoring**: built and measured on GAMUS val; beats
      the oracle constant baseline in all three cities (&sect;4.2).
- [x] Stage 2 Tier C **DEM anchoring** (2026-09-24): built on SRTM 1-arcsec via
      the keyless Skadi endpoint, with disk cache and an offline `LocalDEMSource`.
      Runs end to end through the platform on a real Sentinel-2 Alps scene, but
      **does not beat the constant baseline there** &mdash; Stage 1 depth
      correlates only +0.24 with SRTM terrain at that scale (&sect;4.6).
- [x] **Tile-alignment drift diagnosed and defused** (2026-09-24). Alignment is
      **off by default**; the affine premise behind it does not hold between real
      neighbouring tiles, and the shipped fit was worse than no alignment on both
      test scenes (&sect;4.7).
- [x] **Alignment replacement built and defaulted on** (2026-09-25): global
      offset-only least squares, validated on four real scenes (&sect;4.7.1).
- [ ] **Open: the overlap-band anomaly.** Agreement with SRTM inside overlap
      bands is far worse than in tile interiors for every strategy including no
      alignment. Points at the feathered blend, not at alignment (&sect;4.7).
- [x] **Copernicus GLO-30 added as a pluggable DEM source** (2026-09-27).
      Anonymous AWS Open Data access, disk cache, offline mode, non-square
      posting support and a latitude-band guard. SRTM retained as the fallback
      and still the wired default. Measured on five scenes: it works and
      changes the answer by ~0.004% (&sect;4.8). **Made the universal default
      2026-09-27**; SRTM retained as a documented, tested fallback.
- [x] **Sparse/arid coverage added** (2026-09-27): a Thar desert Sentinel-2
      scene, run end to end (&sect;5.2). Three of the rubric's four landscape
      types now have measured numbers.
- [x] **The planar-ramp result (&sect;4.9), and the alignment re-check it
      forced (&sect;4.9.1).** Whole-scene correlation on orbital-scale scenes is
      largely a trend artefact and a grey channel beats the depth model on
      Mumbai, so &sect;4.7.1's metric was foolable. Re-scored detrended,
      alignment still wins (0.2209 against 0.1319 mean |r|) and **stays on**.
      Quote &sect;4.9.1's numbers, not &sect;4.7.1's.
- [x] **`prefer_ground` default fixed 2026-09-27**: derived from the source's
      terrain/surface flag rather than a constant (&sect;4.8).
- [ ] **Open: the albedo caveat has no fix, only disclosure.** On Zermatt a
      grey channel scores +0.2173 against the DEM's +0.2380. Every correlation
      presented as a depth result needs the control run beside it (&sect;4.9).
- [ ] **Open: forested coverage.** The last uncovered rubric landscape type.
      Depends on Earthdata credentials for GEDI; not started.
- [ ] Stage 2 Tier B (IM2ELEVATION): weights downloaded, integrated as baseline/warm-start
- [ ] Stage 2 Tier A (RDAH-Net reimplementation): architecture built, training on DFC2019 in progress
- [ ] DFC2019-Track1 access secured, held-out validation split defined
- [x] Renderer scale corrections (2026-09-24). Mesh horizontal spacing is in
      metres only when the scene is **both** metric and carries `pixel_size_m`;
      a relative scene with a known pixel size (georeferenced imagery Stage 2
      could not calibrate) keeps vertex-unit spacing, because a 25 km
      horizontal extent against a few hundred unitless vertical units renders
      as a pancake and there is no true scale to honour. Separately, the
      **height colour ramp had never worked**: the per-vertex colour attribute
      was written to the previous mesh's already-disposed geometry, so every
      ramp render was solid black. Both found by looking, not by tests.
- [x] Stage 3: mesh + texture pipeline working from a Stage 2 output —
      `src/stage3_render/`, fed by `tools/export_for_viewer.py`. Renderer takes
      a heightmap grid + texture and is agnostic to metres vs relative units,
      so both pipeline branches converge on it as designed.
- [x] Stage 3: navigation controls implemented and tested (orbit +
      first-person pointer-lock flythrough). **Verified working in a real
      browser on 2026-09-24**, not only in code: pointer lock engages, mouse
      look responds, W/A/S/D + Space/Shift move at `extent x 0.18` per second
      (scene-derived, so a 25 km alpine scene and a 338 m city tile both feel
      right), Ctrl boosts 3.5x, and orbit/fly switch without reloading. Headless
      browsers refuse pointer lock ("root document is not valid for pointer
      lock"), so this can only be checked headed &mdash; which is why it went
      three sessions unconfirmed. Three gaps were found and closed at the same
      time: the camera could descend through the terrain and fly out
      indefinitely (now bounded by `clampFlyPosition`, floor read from the
      source raster under the camera and scaled by the exaggeration, radius
      0.75x extent, ceiling 1.5x extent); the "click the scene to resume
      flying" hint had nothing listening for the click; and nothing on screen
      said Esc releases the pointer while it was captured.
- [x] **DSM download** (2026-09-24) &mdash; `src/webapp/dsm_export.py` +
      `GET /api/scenes/{id}/dsm.tif`, offered as a control in the results view.
      This closes the deliverable *"outputs a high-fidelity DSM in a standard
      geospatial format"*, which until now existed only as Stage 1's relative-depth
      GeoTIFF on disk. The raster is built from the same `height.bin` the viewer
      draws, so file and picture cannot disagree (asserted in tests). A
      georeferenced upload keeps its CRS and transform, carried through Stage 1
      and now recorded in `scene.json` under `georeferencing`; verified on a real
      upload (EPSG:32630 in, EPSG:32630 and an identical transform out). An
      upload with no georeferencing produces a valid float32 TIFF with **no CRS**
      and a pixel-grid transform &mdash; QGIS opens it, and nothing in it claims a
      position on Earth. Units travel in the filename (`_DSM_metres` vs
      `_rDSM_relative_unitless`), the band description and the TIFF tags, because
      a float32 raster of metres and one of unitless depth are indistinguishable
      by inspection once downloaded.
- [x] Interactive Visualization Platform (`src/webapp/`) — upload imagery, view
      reconstructed terrain, validate against reference heights. All three
      capabilities the problem statement names are reachable from the browser.
      Validation reuses the harness rather than recomputing, so a figure in the
      UI equals what `run_validation.py` prints.
- [x] Measurement tools in the renderer — the organizer README's *"structural
      height analysis, and slope assessment"* alongside navigation. Height is
      base→top difference; slope is two-point grade plus a windowed local
      gradient, reported in degrees and % grade. **Slope requires a ground
      sample distance** (`pixel_size_m` in the scene payload, 0.33 m for
      GAMUS): an angle is a vertical over a horizontal distance, and with pixel
      size unknown the horizontal leg has no length, so slope is disabled
      rather than guessed. Measurements read the source raster, never the
      displayed mesh, so vertical exaggeration cannot corrupt them (verified in
      the live app at 1x/3x/6x/12x: identical cells, identical result).
- [ ] Standalone build/deployment packaging tested end to end
- [ ] Validation metrics (RMSE/MAE/correlation by land-cover type) computed and documented
- [ ] Technical documentation drafted
