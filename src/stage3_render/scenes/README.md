# Scenes

Scene payloads (`height.bin`, `texture.png`) are gitignored: ~6 MB each and
fully regenerable. `scene.json` and `index.json` are kept so the layout is
visible.

Rebuild one with:

```bash
python tools/export_for_viewer.py \
    --height <heights>.npy --units metres \
    --texture <tile>.png --invalid-from <ground_truth_ndsm>.npy \
    --output src/stage3_render/scenes/<name> --index
```

`--invalid-from` matters when rendering a *prediction*: a Tier C height map
contains no fill marker of its own, so the no-data region has to come from the
ground truth (or the source raster's nodata mask). Without it the renderer
draws a surface across pixels where nothing is known.
