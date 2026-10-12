# Single-View RGB to 3D Elevation — Stage 1

Converts a single-view optical RGB remote sensing image into a dense
**relative depth map** using [Depth Anything V2][dav2]. This is Stage 1 of a
three-stage pipeline (SIH 2026, ISRO/SAC); Stages 2 and 3 are not implemented
yet.

> **Stage 1 output is unitless.** It is *not* elevation in metres, and nothing
> here can make it so. Converting relative depth to absolute height is Stage 2's
> job and requires a coarse DEM or ground control points. Every artifact Stage 1
> writes carries this caveat in its metadata.

```
INPUT (PNG/JPG or GeoTIFF)
  └─> Stage 1  Relative Depth Extraction   ← this module
        └─> Stage 2  Scale Calibration     (not started)
              └─> Stage 3  3D Visualization (not started)
```

---

## Quick start

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

# Fast tests — no model download, no network, ~1 second
./.venv/bin/python -m pytest -m "not slow"

# Run on one image
./.venv/bin/python run_stage1.py \
    --input sample_data/scene.tif \
    --output-dir outputs/ \
    --config configs/default.yaml
```

The first run downloads the checkpoint (≈1.3 GB for Large, ≈100 MB for Small)
into the Hugging Face cache. Add `--model-size small` while iterating.

`sample_data/` ships empty on purpose — add your own imagery. Nothing in the
test suite depends on it.

---

## Command line

```
run_stage1.py --input PATH --output-dir DIR [--config YAML] [--log-level LEVEL]
  model and tiling: --model-size {small,base,large} --model-id REPO
                    --max-tile-size PX --overlap PX --feather {cosine,linear}
                    --align-tiles/--no-align-tiles --device {auto,cuda,mps,cpu}
                    --allow-mps/--no-allow-mps --half-precision/--no-half-precision
  input handling:   --recursive/--no-recursive --extensions EXT [EXT ...]
                    --stretch-percentiles LOW HIGH --memory-safety-fraction FRAC
  outputs:          --colormap {viridis,turbo} --overwrite/--no-overwrite
                    --save-npy/--no-save-npy --save-preview/--no-save-preview
                    --save-geotiff/--no-save-geotiff --save-metadata/--no-save-metadata
```

**Every setting is available in both layers.** Each key in `configs/default.yaml`
has a matching CLI flag, and every boolean flag has both directions (`--x` and
`--no-x`), so a value set in the config file can always be overridden either
way from the command line.

`--input` takes a single file **or** a directory (batch mode). In batch mode a
file that fails is logged and skipped; the rest of the batch continues and a
`stage1_run_summary.json` records what happened.

Settings resolve in three layers, each beating the one before:

1. built-in defaults (`src/stage1_depth/config.py`)
2. the YAML file passed to `--config` (see `configs/default.yaml`)
3. the CLI flags above

Exit codes: `0` all good · `1` batch ran but some files failed · `2` could not
start (bad config, missing input, checkpoint would not load) · `130` Ctrl-C.

### Examples

```bash
# Batch a directory, small checkpoint, verbose per-tile logging
./.venv/bin/python run_stage1.py --input sample_data/ --output-dir outputs/ \
    --config configs/default.yaml --model-size small --log-level DEBUG

# Large scene on a memory-constrained GPU
./.venv/bin/python run_stage1.py --input big_scene.tif --output-dir outputs/ \
    --max-tile-size 512 --overlap 96 --half-precision

# Resume an interrupted batch without redoing finished images
./.venv/bin/python run_stage1.py --input sample_data/ --output-dir outputs/ \
    --no-overwrite
```

---

## Outputs

Per input image, written to `--output-dir`:

| File | What it is |
|---|---|
| `<name>_depth.npy` | **The deliverable.** Full-precision float32 relative depth on the source pixel grid. |
| `<name>_depth_preview.png` | Colorized preview, normalised per-image. Display only — see the caveat below. |
| `<name>_depth.tif` | Single-band float32 GeoTIFF carrying the source CRS and transform. Written **only** if the input was georeferenced. |
| `<name>_stage1.json` | Reproducibility sidecar — see below. |

The sidecar keeps **three identities separate and explicitly named**, because a
single unlabelled "commit hash" is worse than none once a validation writeup
cites it:

| Block | Answers |
|---|---|
| `code` | *Which code ran?* This repo's `git_commit`, branch, and `git_is_dirty` — a run made from a dirty tree is not reproducible from the commit alone. |
| `model` | *Which weights ran?* `model_id` / `huggingface_repo` plus `huggingface_revision_sha`, the resolved HF revision. A HF repo is mutable, so the id alone does not pin the weights. |
| `environment` | *On what?* Versions of torch, torchvision, transformers, numpy, rasterio, Pillow, PyYAML, plus Python and platform. |

It also records input dimensions, band selection and why, tile count and
per-tile alignment, timings, depth statistics, the timestamp and the caveats.

**The preview PNG is normalised per-image and is not comparable between
images.** Two previews that look equally bright say nothing about the two
scenes having similar elevation. Only the `.npy`/GeoTIFF carry the values
Stage 2 calibrates.

---

## How it works

| Module | Responsibility |
|---|---|
| `config.py` | Frozen, validated settings; YAML + CLI override resolution. |
| `device.py` | CUDA → Apple Metal → CPU auto-detection; reports the device name. |
| `io_utils.py` | Input discovery, PNG/JPEG and GeoTIFF decode, memory guard. |
| `tiling.py` | Tile planning, scale/shift alignment, feathered stitching. **No torch dependency** — fully unit-testable. |
| `depth_model.py` | Checkpoint loading and one forward pass. |
| `pipeline.py` | Per-image sequence and the batch loop. |
| `outputs.py` | `.npy`, preview PNG, GeoTIFF and JSON writers. |
| `colormaps.py` | Embedded viridis/turbo tables (no matplotlib dependency). |
| `interfaces.py` | The Stage 1 → Stage 2 handoff contract. Contains no Stage 2 logic. |

### Tiling and stitching

Images larger than `max_tile_size` (default 1024 px) are processed as
overlapping tiles and blended back together. Two things happen on stitch, and
only the second is what most tiling code does:

1. **Scale/shift alignment.** Depth Anything V2 predicts *relative* depth — each
   forward pass is correct only up to an arbitrary affine transform of its own
   output, so two neighbouring tiles can disagree about the numeric value of the
   same rooftop. Each tile is least-squares aligned to the pixels its already
   placed neighbours wrote, before blending. Disable with `--no-align-tiles` for
   debugging only.
2. **Feathered blending.** Each tile carries a weight mask that tapers across
   the overlap (raised-cosine by default), accumulated alongside the values and
   divided out at the end. This is not an average of the overlap: an
   equal-weight average leaves a discontinuity in the derivative at the overlap
   boundary, which becomes a visible ridge in the Stage 3 mesh.

Per-tile scale and shift are recorded in the sidecar — a tile that needed a
scale far from 1.0 marks a seam worth eyeballing.

### Input handling notes

- **Alpha is never composited.** RGB channels are used exactly as stored and
  alpha is kept as a validity mask. Compositing onto black would invent dark
  terrain in transparent regions, and the model would faithfully turn that into
  invented geometry.
- **GeoTIFF band selection** honours the file's `colorinterp` tags when present;
  otherwise bands 1/2/3 are assumed to be R/G/B and that assumption is logged
  and written to the sidecar. Single-band (panchromatic) input is replicated
  across the three channels.
- **Non-8-bit rasters** (e.g. 16-bit satellite GeoTIFFs) get a per-band 2–98
  percentile stretch, computed over valid pixels only so a nodata border cannot
  skew it. The stretch bounds are recorded.
- **Georeferencing is preserved** through Stage 1 even though Stage 1 does not
  use it, because Stage 2's absolute-height branch depends on it.
- **Oversized images fail with an explanation**, before allocation, rather than
  being killed by the OS. Note that tiling caps the *model's* memory, not the
  full-resolution accumulators, so a smaller tile size does not fix this — the
  error says so and suggests downsampling or windowing instead.

---

## Testing

```bash
./.venv/bin/python -m pytest -m "not slow"   # 142 tests, ~2s, no model needed
./.venv/bin/python -m pytest -m slow         # 4 tests, needs the checkpoint
./.venv/bin/python -m pytest                 # everything
```

The fast suite covers tile geometry, blending, alignment, config precedence and
validation, image decoding and failure modes, the memory guard, the full
pipeline (against a stand-in model), and the CLI including its exit codes. It
needs no network, no GPU and no checkpoint.

The slow suite loads the real **Small** checkpoint and checks that it wires up,
records its own provenance, leaves no detectable seams on a tiled run, and that
the CLI works start to finish. Small rather than Large on purpose: these tests
ask "is it wired up correctly", which Small settles just as well. Accuracy is
Stage 2's question and is measured against LiDAR, not asserted here.

---

## Known limitations

- **Tiled and whole-image runs do not produce the same depth map.** Monocular
  depth is context-dependent: a 512 px crop gets a different — internally
  consistent, but different — answer than the full scene. Measured on a
  synthetic scene, individual tile predictions correlated with the whole-image
  prediction over the same region between r=0.01 and r=0.76, *before* any
  stitching. Alignment and feathering remove the seams, not this disagreement;
  no stitching scheme can, because the tiles genuinely disagree. This is a
  Stage 2 accuracy consideration: validation runs should hold tile size fixed,
  and it is worth measuring RMSE as a function of tile size once ground truth is
  available.
- **Relative depth is not height.** For satellite geometry, the two are not even
  proportional — see `docs/PROJECT_CONTEXT.md` §2.
- **Vegetation and dense forest** are a documented weak point for every method
  in this pipeline, and the rubric asks about forested stability explicitly.
- **Non-georeferenced inputs can never yield metric output**, at any later
  stage.

---

## Validation harness

A separate deliverable from Stage 2 (`src/validation/`, CLI `run_validation.py`).
It scores a predicted height map against GAMUS ground truth.

```bash
# Score the constant-height baseline every method must beat
./.venv/bin/python run_validation.py --ground-truth sample_data \
    --splits configs/eval_splits.json --split val --baseline \
    --output outputs/baseline_report.json

# Score real predictions (must already be in metres)
./.venv/bin/python run_validation.py --ground-truth sample_data \
    --predictions outputs/ --units metres --producer "my-method"
```

Four things it will not let you do, each preventing a specific way of producing
a confident wrong number:

- **Score a relative depth map as if it were metres.** Stage 1 output is
  unitless; the harness rejects it, and rejects a "metres" claim that
  contradicts an accompanying Stage 1 sidecar.
- **Quote a pooled cross-city number as the headline.** DC, NYC and PHL nDSM
  use three different conventions. A pooled figure exists in its own block with
  the caveat attached inline.
- **Report a metric without its masking rule.** Every result records the rule
  and how many pixels each clause removed.
- **Mistake a plausible RMSE for success.** A constant-height predictor is
  built in; a method that does not beat it has not demonstrably learned
  anything.

Evaluation splits are **frozen** in `configs/eval_splits.json`. GAMUS ships no
NYC tiles in validation while its test set is ~35% NYC, so the frozen split
moves a deterministic sample of NYC train tiles into val; the rule, seed and
rationale are recorded in the file.

## For Stage 2

```python
from stage1_depth.interfaces import DepthMapHandoff

handoff = DepthMapHandoff.from_metadata("outputs/scene_stage1.json")
handoff.relative_depth   # float32 (H, W), unitless, larger = higher
handoff.is_georeferenced # the SECOND gate: DEM anchoring vs relative-only.
                         # Supplied reference heights take precedence and give
                         # absolute metres with or without a CRS.
handoff.crs, handoff.transform
```

`interfaces.calibrate_to_absolute_height()` is a documented signature that
raises `NotImplementedError` — it fixes the contract the three calibration
tiers will satisfy. Implement it in `src/stage2_calibration/`, not there.

[dav2]: https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf

## License

DepthWizard's own source code is released under the **Apache License 2.0**.
See the [LICENSE](LICENSE) file for the full text and the [NOTICE](NOTICE)
file for copyright and third-party attributions.

We chose Apache-2.0 because it is an OSI-approved open source licence, it
matches the licence of the Depth Anything V2 code and of the Hugging Face
`transformers` library this project builds on, and it includes an explicit
patent grant.

### Third-party components keep their own licences

This project does not relicense anything it depends on. It does not include
any model weights. It bundles two small third-party items, three.js (in
`src/stage3_render/vendor/`) and six GAMUS sample images (in `sample_data/`),
and both are credited in NOTICE.

| Component | Licence | What it means for you |
|---|---|---|
| Depth Anything V2 code | Apache-2.0 | Free to use and modify |
| Depth Anything V2 Small weights | Apache-2.0 | Free to use |
| Depth Anything V2 Large weights | CC-BY-NC-4.0 | **Non-commercial use only** |
| RDAH-Net code | MIT | Not included here; keep its notice if you reuse its code |
| RDAH-Net checkpoints | No licence stated | Not redistributed here; get them from the authors |
| GAMUS dataset and the six sample images | CC-BY-4.0 | Attribution required |
| three.js r170 (bundled) | MIT | Notice kept in `src/stage3_render/vendor/` |
| Copernicus DEM GLO-30 | Free licence, attribution required | See NOTICE for the required wording |

**Important:** the accuracy figures reported for this project were produced
with the Depth Anything V2 **Large** model. Running the pipeline with Large
therefore means your use is limited to non-commercial purposes, even though
DepthWizard's own code is Apache-2.0. The Small model can be used without that
restriction, but we have not measured its accuracy in this project.
