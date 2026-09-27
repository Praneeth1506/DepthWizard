# sample_data/

Intentionally empty of imagery.

Stage 1's unit tests do **not** read from this directory — the tiling and
stitching tests synthesise dummy NumPy arrays in-process, so they run with no
sample data present.

Drop real inputs here to exercise the CLI and the end-to-end smoke test:

- `*.png`, `*.jpg`, `*.jpeg` — non-georeferenced branch (produces an rDSM
  downstream in Stage 2).
- `*.tif`, `*.tiff` — GeoTIFF; if the file carries a valid CRS, Stage 1
  propagates the CRS/transform to its GeoTIFF output for Stage 2's
  georeferenced branch.

The end-to-end smoke test (`tests/test_end_to_end.py`) picks up the first
readable image in this directory if one exists, and otherwise generates a
synthetic RGB image in a temp dir, so it works either way.
