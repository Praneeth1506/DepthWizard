/**
 * Unit tests for the measurement tools, against synthetic scenes with known
 * answers: a cube of known height and a ramp of known slope.
 *
 * Run: node --test src/stage3_render/test/measure.test.js
 *
 * The exaggeration test is the one that matters most. Measuring the displayed
 * geometry instead of the source heights is an easy bug to ship and produces
 * numbers that are wrong by exactly the slider setting — plausible-looking,
 * and wrong.
 */

import { strict as assert } from 'node:assert';
import { describe, test } from 'node:test';

import { buildTerrainGeometry } from '../js/heightmap.js';
import {
  MEASURE_NO_DATA,
  MEASURE_OK,
  MEASURE_OUT_OF_BOUNDS,
  formatMeasurement,
  localGradient,
  measureHeight,
  measureSlope,
  sampleHeight,
  slopeUnavailableReason,
  worldToPixel,
} from '../js/measure.js';

const SIZE = 64;

/** Scene metadata for a metric raster with a known ground sample distance. */
const METRIC = { width: SIZE, height: SIZE, is_metric: true, pixel_size_m: 0.5 };
/** Same grid, but unitless relative depth and unknown pixel size. */
const RELATIVE = { width: SIZE, height: SIZE, is_metric: false, pixel_size_m: null };

/** Flat ground at 0 with a 20 m cube occupying the middle. */
function cubeScene(blockHeight = 20) {
  const h = new Float32Array(SIZE * SIZE);
  for (let r = 16; r < 48; r += 1) {
    for (let c = 16; c < 48; c += 1) h[r * SIZE + c] = blockHeight;
  }
  return h;
}

/** A ramp rising `perPixel` metres for every pixel step in +X. */
function rampScene(perPixel = 0.25) {
  const h = new Float32Array(SIZE * SIZE);
  for (let r = 0; r < SIZE; r += 1) {
    for (let c = 0; c < SIZE; c += 1) h[r * SIZE + c] = c * perPixel;
  }
  return h;
}

describe('structural height', () => {
  test('measures a known cube from its base to its roof', () => {
    const m = measureHeight({ col: 5, row: 32 }, { col: 32, row: 32 }, cubeScene(20), METRIC);
    assert.equal(m.status, 'ok');
    assert.equal(m.base, 0);
    assert.equal(m.top, 20);
    assert.equal(m.rise, 20);
  });

  test('is signed, so measuring downwards reports a negative rise', () => {
    const m = measureHeight({ col: 32, row: 32 }, { col: 5, row: 32 }, cubeScene(20), METRIC);
    assert.equal(m.rise, -20);
  });

  test('single-point sampling returns the raster value', () => {
    assert.equal(sampleHeight(cubeScene(12), METRIC, 32, 32).height, 12);
    assert.equal(sampleHeight(cubeScene(12), METRIC, 0, 0).height, 0);
  });

  test('a no-data endpoint refuses rather than interpolating', () => {
    const h = cubeScene(20);
    h[32 * SIZE + 32] = NaN;
    const m = measureHeight({ col: 5, row: 32 }, { col: 32, row: 32 }, h, METRIC);
    assert.equal(m.status, MEASURE_NO_DATA);
    assert.equal(m.rise, null, 'a refused measurement must not carry a number');
  });

  test('an off-mesh endpoint is refused', () => {
    const m = measureHeight({ col: 5, row: 5 }, { col: 999, row: 5 }, cubeScene(), METRIC);
    assert.equal(m.status, MEASURE_OUT_OF_BOUNDS);
    assert.equal(m.rise, null);
  });
});

describe('vertical exaggeration must not corrupt measurements', () => {
  test('the same cube measures 20 m at every exaggeration setting', () => {
    const heights = cubeScene(20);
    for (const exaggeration of [0.2, 1, 3, 12]) {
      // Build the mesh the viewer would display at this setting...
      const geometry = buildTerrainGeometry({
        heights, width: SIZE, height: SIZE, resolution: SIZE, exaggeration,
      });
      // ...confirm the DISPLAYED geometry really is scaled,
      const displayed = geometry.positions[((32 * geometry.gridWidth) + 32) * 3 + 1];
      assert.equal(displayed, 20 * exaggeration,
        'precondition: the mesh should be exaggerated');
      // ...and that the measurement ignores it.
      const m = measureHeight({ col: 5, row: 32 }, { col: 32, row: 32 }, heights, METRIC);
      assert.equal(m.rise, 20, `exaggeration ${exaggeration} leaked into the measurement`);
    }
  });

  test('slope is unaffected by exaggeration too', () => {
    const heights = rampScene(0.25);
    const baseline = measureSlope({ col: 10, row: 32 }, { col: 30, row: 32 }, heights, METRIC);
    for (const exaggeration of [0.5, 4, 10]) {
      buildTerrainGeometry({
        heights, width: SIZE, height: SIZE, resolution: SIZE, exaggeration,
      });
      const m = measureSlope({ col: 10, row: 32 }, { col: 30, row: 32 }, heights, METRIC);
      assert.equal(m.degrees, baseline.degrees);
      assert.equal(m.percent, baseline.percent);
    }
  });
});

describe('slope', () => {
  test('a known ramp gives the right angle and grade', () => {
    // 0.25 m rise per pixel, 0.5 m pixels -> 0.5 m per metre -> 50% -> 26.565 deg.
    const m = measureSlope({ col: 10, row: 32 }, { col: 30, row: 32 }, rampScene(0.25), METRIC);
    assert.equal(m.status, 'ok');
    assert.ok(Math.abs(m.percent - 50) < 1e-9, `expected 50% grade, got ${m.percent}`);
    assert.ok(Math.abs(m.degrees - 26.565051) < 1e-5, `expected 26.565 deg, got ${m.degrees}`);
  });

  test('flat ground is zero slope', () => {
    const m = measureSlope({ col: 5, row: 5 }, { col: 40, row: 40 },
      new Float32Array(SIZE * SIZE), METRIC);
    assert.equal(m.degrees, 0);
    assert.equal(m.percent, 0);
  });

  test('run uses true horizontal distance, including diagonals', () => {
    const m = measureSlope({ col: 0, row: 0 }, { col: 3, row: 4 }, rampScene(0), METRIC);
    // 3-4-5 triangle in pixels, at 0.5 m per pixel.
    assert.ok(Math.abs(m.run - 2.5) < 1e-9, `expected 2.5 m run, got ${m.run}`);
  });

  test('without a known pixel size, no angle is produced', () => {
    const m = measureSlope({ col: 10, row: 32 }, { col: 30, row: 32 },
      rampScene(0.25), RELATIVE);
    assert.equal(m.pixelSizeKnown, false);
    assert.equal(m.degrees, null, 'an angle needs a horizontal scale');
    assert.equal(m.percent, null);
  });

  test('identical points are refused rather than dividing by zero', () => {
    const m = measureSlope({ col: 7, row: 7 }, { col: 7, row: 7 }, rampScene(), METRIC);
    assert.equal(m.status, 'zero_run');
    assert.equal(m.degrees, null);
  });

  test('a no-data endpoint refuses', () => {
    const h = rampScene(0.25);
    h[32 * SIZE + 30] = NaN;
    const m = measureSlope({ col: 10, row: 32 }, { col: 30, row: 32 }, h, METRIC);
    assert.equal(m.status, MEASURE_NO_DATA);
    assert.equal(m.degrees, null);
  });
});

describe('local gradient', () => {
  test('matches the known ramp grade', () => {
    const g = localGradient({ col: 32, row: 32 }, rampScene(0.25), METRIC, 4);
    assert.ok(Math.abs(g.percent - 50) < 1e-6, `expected 50%, got ${g.percent}`);
    assert.ok(Math.abs(g.degrees - 26.565051) < 1e-5);
  });

  test('is zero on flat ground', () => {
    const g = localGradient({ col: 32, row: 32 }, new Float32Array(SIZE * SIZE), METRIC);
    assert.equal(g.degrees, 0);
  });

  test('refuses near a hole instead of reading across it', () => {
    const h = rampScene(0.25);
    h[32 * SIZE + 36] = NaN;
    const g = localGradient({ col: 32, row: 32 }, h, METRIC, 4);
    assert.equal(g.status, MEASURE_NO_DATA);
    assert.equal(g.degrees, null);
  });

  test('refuses at the raster edge rather than clamping', () => {
    const g = localGradient({ col: 1, row: 32 }, rampScene(0.25), METRIC, 4);
    assert.equal(g.status, MEASURE_OUT_OF_BOUNDS);
  });

  test('without a pixel size, no angle is produced', () => {
    const g = localGradient({ col: 32, row: 32 }, rampScene(0.25), RELATIVE);
    assert.equal(g.pixelSizeKnown, false);
    assert.equal(g.degrees, null);
  });
});

describe('world to pixel mapping', () => {
  test('mesh corners map to raster corners', () => {
    const g = buildTerrainGeometry({
      heights: cubeScene(), width: SIZE, height: SIZE, resolution: SIZE,
    });
    const first = worldToPixel(g.positions[0], g.positions[2], METRIC, g.gridWidth, g.gridHeight);
    assert.deepEqual({ col: first.col, row: first.row }, { col: 0, row: 0 });
    const n = g.positions.length;
    const last = worldToPixel(g.positions[n - 3], g.positions[n - 1], METRIC,
      g.gridWidth, g.gridHeight);
    assert.deepEqual({ col: last.col, row: last.row }, { col: SIZE - 1, row: SIZE - 1 });
  });

  test('a decimated mesh still maps to full-resolution pixels', () => {
    // A measurement must not get coarser because the display mesh was reduced.
    const scene = { width: 1024, height: 1024, is_metric: true, pixel_size_m: 0.33 };
    const g = buildTerrainGeometry({
      heights: new Float32Array(1024 * 1024), width: 1024, height: 1024, resolution: 128,
    });
    const n = g.positions.length;
    const last = worldToPixel(g.positions[n - 3], g.positions[n - 1], scene,
      g.gridWidth, g.gridHeight);
    assert.equal(last.col, 1023);
    assert.equal(last.row, 1023);
  });
});

describe('unit presentation', () => {
  test('a relative scene never renders a bare number', () => {
    const text = formatMeasurement(14.2, RELATIVE);
    assert.ok(!text.includes('m'), `"${text}" must not read as metres`);
    assert.ok(text.includes('rel'), `"${text}" must carry a unitless marker`);
  });

  test('a metric scene is labelled in metres', () => {
    assert.equal(formatMeasurement(14.2, METRIC), '14.20 m');
  });

  test('a refused measurement formats as a placeholder, not zero', () => {
    assert.equal(formatMeasurement(null, METRIC), '--');
    assert.equal(formatMeasurement(NaN, METRIC), '--');
  });
});

describe('slope availability', () => {
  const HEIGHTS = new Float32Array(SIZE * SIZE).fill(10);

  test('a metric scene with a pixel size can report an angle', () => {
    assert.equal(slopeUnavailableReason(METRIC), null);
  });

  test('a scene with no pixel size cannot', () => {
    assert.equal(slopeUnavailableReason(RELATIVE), 'no_pixel_size');
  });

  test('a RELATIVE scene with a known pixel size still cannot', () => {
    // The trap: a georeferenced image whose calibration falls back to relative
    // has a real horizontal metre and an arbitrary vertical unit. Gating on
    // pixel size alone let it compute atan(unitless / metres) and print the
    // result as degrees.
    const scene = { width: SIZE, height: SIZE, is_metric: false, pixel_size_m: 0.33 };
    assert.equal(slopeUnavailableReason(scene), 'relative_heights');

    const slope = measureSlope({ col: 2, row: 2 }, { col: 20, row: 2 }, HEIGHTS, scene);
    assert.equal(slope.pixelSizeKnown, false);
    assert.equal(slope.unavailable, 'relative_heights');
    assert.equal(slope.degrees, null, 'no angle may be produced for unitless heights');
    assert.equal(slope.percent, null);

    const gradient = localGradient({ col: 20, row: 20 }, HEIGHTS, scene);
    assert.equal(gradient.degrees, null);
    assert.equal(gradient.unavailable, 'relative_heights');
  });

  test('height differences are still available on that scene', () => {
    // Slope is refused, but a difference of two unitless values is fine as
    // long as it is labelled unitless.
    const scene = { width: SIZE, height: SIZE, is_metric: false, pixel_size_m: 0.33 };
    const rise = measureHeight({ col: 2, row: 2 }, { col: 20, row: 2 }, HEIGHTS, scene);
    assert.equal(rise.status, MEASURE_OK);
    assert.ok(formatMeasurement(rise.rise, scene).endsWith('rel'));
  });
});
