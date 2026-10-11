# GAMUS segmentation head

A six-class land-cover head trained on GAMUS labels over a **frozen** Depth
Anything V2 Small encoder. It exists to tell Stage 3's renderer which height
discontinuities are buildings (extrude walls), which are tree canopy (leave
rounded) and which are water or ground (leave flat).

## Why this rather than a pretrained model

No permissively-licensed pretrained aerial segmentation model was found. GeoSeg
publishes backbones only, not LoveDA-trained weights; LoveDA itself is
CC BY-NC-SA 4.0 academic-use-only; and every HuggingFace substitute checked was
either an unlicensed anonymous pickle or the wrong sensor. See
`docs/PROJECT_CONTEXT.md` section 5.3.

## Licensing

- **Training data:** GAMUS, CC-BY-4.0. Attribution required; no commercial bar.
- **Backbone:** Depth Anything V2 **Small**, Apache-2.0. Small is deliberate —
  the Base and Large checkpoints are CC-BY-NC-4.0, and taking one for a few
  points of accuracy would reintroduce exactly the restriction this whole
  exercise avoided.
- **This head:** ours, trained here. Inherits GAMUS's attribution requirement.

## Measured

139 train / 38 val tiles from the frozen splits, 20 epochs, ~3 minutes on an M4.

| Class | IoU | What the renderer does with it |
|---|---|---|
| building | **0.77** | extrude walls at the footprint |
| tree | **0.66** | no walls, keep rounded |
| road | 0.62 | flat |
| low-vegetation | 0.58 | flat |
| water | **0.48** | flat |
| ground | 0.45 | flat |

Overall accuracy 0.765, mIoU 0.592. Ground and low-vegetation are the weakest
and it does not matter: both mean "flatten", so confusing them changes nothing
that is drawn.

## Operating envelope, which is a hard limit

Trained at GAMUS's 0.33 m/px. Degrading a labelled tile to simulate coarser
sensors:

| Ground sample distance | building IoU |
|---|---|
| 0.33 m | 0.593 |
| 0.66 m | 0.597 |
| 1.32 m | 0.587 |
| 2.64 m | 0.538 |
| 5.28 m | 0.381 |
| 9.90 m | **0.023** |

**Building detection is dead by 10 m/px**, where a building spans one to three
pixels. Confirmed on a real 10 m Sentinel-2 scene of Madrid: the model labelled
the dense urban core as tree and missed the motorway network entirely. The
renderer therefore refuses to segment above 2.5 m/px and says so on screen
rather than silently producing nothing.

## Known limitation, recorded and not chased

The head predicts on a 37x37 grid upsampled to full resolution: about 9 m of
ground per prediction cell at 0.33 m/px. Individual suburban houses are smaller
than one cell and merge into blocks. City blocks come out right; individual
houses do not. Finer inference windows would fix it at proportional cost.

## Where the weights are

`gamus_head.pt` (11.3 MB) is **deliberately not in git**: see the project's
`.gitignore`. Binary weights committed to a repository stay in its history
forever, and this file is reproducible — it is three conv layers over a frozen
encoder, 20 epochs, about three minutes on an M4.

To rebuild it, retrain against the frozen splits in `configs/eval_splits.json`
with the recipe in `docs/PROJECT_CONTEXT.md` section 5.4. Without the file,
`src/webapp/segmentation.py` reports that no mask is available and the viewer
says so; nothing crashes and no scene silently loses its land cover.
