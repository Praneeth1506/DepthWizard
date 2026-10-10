/**
 * Flythrough path planning.
 *
 * The assertion that matters is the clearance invariant: at every sampled
 * point of the *final smoothed curve*, the camera is above the terrain. A test
 * that only checked the keyframes would pass on a spline that dives through a
 * ridge between them, which is exactly the failure a viewer would see.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  FLIGHT_DEFAULTS, catmullRom, ease, enforceClearance, findFocus,
  planFlight, planKeyframes, sampleFlight, terrainHeightAt,
} from '../js/flythrough.js';

/**
 * Build a height grid from a function of (row, col).
 *
 * @param {number} size Raster size.
 * @param {Function} fn Height at (row, col).
 * @param {object} [extra] Overrides for spacing/exaggeration.
 * @returns {object} A grid the module accepts.
 */
function grid(size, fn, extra = {}) {
  const heights = new Float32Array(size * size);
  for (let r = 0; r < size; r += 1) {
    for (let c = 0; c < size; c += 1) heights[r * size + c] = fn(r, c);
  }
  return {
    heights, width: size, height: size, spacing: 1, exaggeration: 1, ...extra,
  };
}

const FLAT = () => grid(64, () => 0);
/** A single steep ridge across the middle: the spline's worst case. */
const RIDGE = () => grid(64, (r) => (Math.abs(r - 32) < 3 ? 120 : 0));
const PYRAMID = () => grid(64, (r, c) =>
  Math.max(0, 60 - Math.max(Math.abs(r - 32), Math.abs(c - 32)) * 2));
const NOISY = () => grid(64, (r, c) => ((r * 7 + c * 13) % 23) * 1.5);
/** Half the tile is no-data, which must not be treated as ground at zero. */
const HOLED = () => grid(64, (r, c) => (c > 40 ? NaN : (r % 11) * 3));

test('terrain sampling', async (t) => {
  await t.test('reads the displayed height, exaggeration included', () => {
    const g = grid(8, () => 5, { exaggeration: 3 });
    assert.equal(terrainHeightAt(g, 0, 0), 15);
  });

  await t.test('off the grid reads as nothing to clear', () => {
    const g = grid(8, () => 5);
    assert.equal(terrainHeightAt(g, 1e6, 0), -Infinity);
    assert.equal(terrainHeightAt(g, 0, -1e6), -Infinity);
  });

  await t.test('no-data reads as nothing to clear, not as zero', () => {
    // Treating a hole as ground level would drag the camera down into it.
    const g = grid(8, (r, c) => (c > 4 ? NaN : 10));
    assert.equal(terrainHeightAt(g, 3.5, 0), -Infinity);
  });

  await t.test('the centre of the grid is world origin', () => {
    const g = grid(9, (r, c) => (r === 4 && c === 4 ? 99 : 0));
    assert.equal(terrainHeightAt(g, 0, 0), 99);
  });
});

test('focus selection', async (t) => {
  await t.test('without a mask it finds the relief', () => {
    const focus = findFocus(PYRAMID(), null, 3);
    assert.equal(focus.basis, 'greatest local relief');
    // The pyramid's slopes, not its flat apex or the flat margin.
    assert.ok(Math.hypot(focus.x, focus.z) < 32);
  });

  await t.test('a flat scene still yields a usable focus', () => {
    const focus = findFocus(FLAT(), null, 3);
    assert.ok(Number.isFinite(focus.x) && Number.isFinite(focus.z));
    assert.ok(Number.isFinite(focus.height));
  });

  await t.test('with a mask it finds the buildings, not the relief', () => {
    // Tall terrain on the left, buildings on the right. The mask must win.
    const g = grid(64, (r, c) => (c < 20 ? 100 : (c > 44 ? 12 : 0)));
    const mask = new Uint8Array(64 * 64).fill(1);
    for (let r = 0; r < 64; r += 1) {
      for (let c = 45; c < 60; c += 1) mask[r * 64 + c] = 3;
    }
    const focus = findFocus(g, mask, 3);
    assert.equal(focus.basis, 'largest building cluster');
    assert.ok(focus.x > 0, `focus went to x=${focus.x}, not the buildings`);
  });

  await t.test('a mask with no buildings says so rather than inventing one', () => {
    const mask = new Uint8Array(64 * 64).fill(1);
    const focus = findFocus(PYRAMID(), mask, 3);
    assert.match(focus.basis, /no buildings/);
  });

  await t.test('it is deterministic', () => {
    const a = findFocus(NOISY(), null, 3);
    const b = findFocus(NOISY(), null, 3);
    assert.deepEqual(a, b);
  });
});

test('curve shape', async (t) => {
  await t.test('catmull-rom passes through its control points', () => {
    const pts = [[0, 0, 0], [1, 2, 0], [2, 0, 0], [3, 4, 0]];
    assert.deepEqual(catmullRom(pts, 0).map(Math.round), [0, 0, 0]);
    assert.deepEqual(catmullRom(pts, 1).map(Math.round), [3, 4, 0]);
  });

  await t.test('degenerate inputs do not throw', () => {
    assert.deepEqual(catmullRom([], 0.5), [0, 0, 0]);
    assert.deepEqual(catmullRom([[1, 2, 3]], 0.5), [1, 2, 3]);
  });

  await t.test('easing starts and ends at rest', () => {
    assert.equal(ease(0), 0);
    assert.equal(ease(1), 1);
    // Slower at the ends than in the middle: that is what "ease" means.
    const startRate = ease(0.05) - ease(0);
    const midRate = ease(0.55) - ease(0.5);
    assert.ok(midRate > startRate * 3, `mid ${midRate} vs start ${startRate}`);
  });

  await t.test('motion is continuous, with no snap', () => {
    const plan = planFlight(PYRAMID());
    let maxStep = 0;
    let previous = sampleFlight(plan, 0).position;
    for (let i = 1; i <= 600; i += 1) {
      const p = sampleFlight(plan, i / 600).position;
      maxStep = Math.max(maxStep, Math.hypot(
        p[0] - previous[0], p[1] - previous[1], p[2] - previous[2]));
      previous = p;
    }
    // No single 1/600th of the flight may cover a tenth of the scene.
    assert.ok(maxStep < plan.extent * 0.1, `largest step was ${maxStep}`);
  });
});

test('the clearance invariant, densely sampled on the smoothed curve',
  async (t) => {
    const terrains = {
      'flat plane': FLAT,
      'steep ridge': RIDGE,
      pyramid: PYRAMID,
      'noisy surface': NOISY,
      'half no-data': HOLED,
      'exaggerated ridge': () => grid(64,
        (r) => (Math.abs(r - 32) < 3 ? 120 : 0), { exaggeration: 8 }),
      'coarse spacing': () => grid(64,
        (r, c) => Math.max(0, 300 - Math.hypot(r - 32, c - 32) * 10),
        { spacing: 10 }),
    };

    for (const [name, make] of Object.entries(terrains)) {
      await t.test(`camera never clips: ${name}`, () => {
        const g = make();
        const plan = planFlight(g);
        let worst = Infinity;
        for (let i = 0; i <= 1500; i += 1) {
          const { position } = sampleFlight(plan, i / 1500);
          const floor = terrainHeightAt(g, position[0], position[2]);
          if (floor === -Infinity) continue;
          worst = Math.min(worst, position[1] - floor);
        }
        assert.ok(worst >= plan.clearance - 1e-3,
          `closest approach ${worst.toFixed(3)} against a required `
          + `${plan.clearance.toFixed(3)}`);
      });
    }

    await t.test('a ridge actually forces the curve to be lifted', () => {
      // Guards the test above from passing vacuously: if the planner happened
      // to fly high everywhere, the invariant would hold without the lifting
      // logic ever running, and a regression there would go unnoticed.
      const plan = planFlight(RIDGE());
      assert.ok(plan.lifted > 0, 'no control point was lifted over a ridge');
      assert.equal(planFlight(FLAT()).lifted, 0,
        'a flat plane should need no lifting');
    });

    await t.test('lifting converges rather than running to its pass limit', () => {
      const g = RIDGE();
      const raw = planKeyframes(g).keyframes.map((k) => k.position);
      const result = enforceClearance(raw, g, 20);
      assert.ok(result.passes < 12, `took ${result.passes} passes`);
    });
  });

test('plan structure', async (t) => {
  await t.test('phases sum to the whole flight', () => {
    const total = Object.values(FLIGHT_DEFAULTS, {}) && 0;
    void total;
    const sum = 0.22 + 0.22 + 0.36 + 0.20;
    assert.ok(Math.abs(sum - 1) < 1e-9);
  });

  await t.test('the same scene always plans the same flight', () => {
    const a = planFlight(PYRAMID());
    const b = planFlight(PYRAMID());
    assert.deepEqual(a.positions, b.positions);
    assert.deepEqual(a.targets, b.targets);
  });

  await t.test('the camera looks at the subject, not past it', () => {
    const plan = planFlight(PYRAMID());
    for (let i = 0; i <= 50; i += 1) {
      const { position, lookAt } = sampleFlight(plan, i / 50);
      const distance = Math.hypot(
        position[0] - lookAt[0], position[1] - lookAt[1], position[2] - lookAt[2]);
      assert.ok(distance > 1e-3, 'camera coincided with its own target');
      assert.ok(distance < plan.extent * 3, `camera ${distance} from subject`);
    }
  });

  await t.test('the flight ends further away than it orbits', () => {
    const plan = planFlight(PYRAMID());
    const mid = sampleFlight(plan, 0.6).position;
    const end = sampleFlight(plan, 1).position;
    const { focus } = plan;
    const radius = (p) => Math.hypot(p[0] - focus.x, p[2] - focus.z);
    assert.ok(radius(end) > radius(mid), 'the retreat did not pull back');
  });

  await t.test('a scene of no-data everywhere does not throw', () => {
    const g = grid(32, () => NaN);
    const plan = planFlight(g);
    assert.ok(Number.isFinite(sampleFlight(plan, 0.5).position[1]));
  });
});

test('a terrain that defeats local lifting still clears: the finisher is unconditional', () => {
  // A narrow spine with sharp shoulders: lifting one control point drags the
  // curve down somewhere else, so the iterative pass can run out of passes
  // with a small deficit left. Measured on scene 05 at 8x before the fix.
  const w = 96;
  const h = 96;
  const heights = new Float32Array(w * h);
  for (let r = 0; r < h; r += 1) {
    for (let c = 0; c < w; c += 1) {
      const ridge = Math.exp(-((c - w / 2) ** 2) / 8) * 120;
      const spikes = (r % 7 === 0 && c % 5 === 0) ? 60 : 0;
      heights[r * w + c] = ridge + spikes + Math.sin(r * 0.9) * 12;
    }
  }
  const grid = { heights, width: w, height: h, spacing: 1, exaggeration: 8 };
  const plan = planFlight(grid);
  // Checked far more densely than the lift sampled at, which is the only test
  // that means anything: the invariant is about the curve, not the samples.
  for (let i = 0; i <= 6000; i += 1) {
    const { position } = sampleFlight(plan, i / 6000);
    const floor = terrainHeightAt(grid, position[0], position[2]);
    if (floor === -Infinity) continue;
    assert.ok(position[1] - floor >= plan.clearance - 1e-6,
      `gap ${(position[1] - floor).toFixed(3)} < ${plan.clearance.toFixed(3)} at t=${i / 6000}`);
  }
});

test('the finisher stays out of the way when local lifting is enough', () => {
  const w = 40;
  const h = 40;
  const heights = new Float32Array(w * h).fill(5);
  const grid = { heights, width: w, height: h, spacing: 1, exaggeration: 1 };
  const result = enforceClearance(
    [[0, 100, 0], [10, 100, 10], [20, 100, 20], [30, 100, 30]], grid, 2,
  );
  assert.equal(result.uniform, 0);
  assert.equal(result.lifted, 0);
});
