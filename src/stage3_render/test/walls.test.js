/**
 * Wall extrusion at height discontinuities.
 *
 * The thing worth asserting is that the faces are actually *vertical*, since
 * the whole point is replacing a ramp. A test that only counted triangles
 * would pass on a slightly-less-steep ramp, which is the bug this feature
 * exists to remove.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  WALL_DEFAULTS, buildTerrainGeometry, wallClassGate, windowExtremes,
} from '../js/heightmap.js';

/**
 * A flat plain with one square plateau: a single known sharp step.
 *
 * @param {number} size Raster size.
 * @param {number} tall Plateau height.
 * @returns {{heights: Float32Array, width: number, height: number}} The raster.
 */
function plateau(size = 16, tall = 10) {
  const heights = new Float32Array(size * size);
  for (let r = 0; r < size; r += 1) {
    for (let c = 0; c < size; c += 1) {
      const inside = r >= 5 && r < 11 && c >= 5 && c < 11;
      heights[r * size + c] = inside ? tall : 0;
    }
  }
  return { heights, width: size, height: size };
}

/**
 * Collect triangles from the wall portion of a built geometry.
 *
 * @param {object} built Result of buildTerrainGeometry.
 * @returns {number[][][]} Each triangle as three [x, y, z] points.
 */
function wallTriangles(built) {
  const out = [];
  for (let i = built.terrainIndexCount; i < built.indices.length; i += 3) {
    out.push([0, 1, 2].map((k) => {
      const v = built.indices[i + k];
      return [built.positions[v * 3], built.positions[v * 3 + 1], built.positions[v * 3 + 2]];
    }));
  }
  return out;
}

/** @returns {object} A built plateau with walls on. */
function builtPlateau(overrides = {}) {
  const { heights, width, height } = plateau();
  return buildTerrainGeometry({
    heights, width, height, resolution: 16, spacing: 1,
    walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0, ...overrides },
  });
}

test('vertical faces', async (t) => {
  await t.test('a sharp step produces wall triangles', () => {
    const built = builtPlateau();
    assert.ok(built.stats.wallTriangleCount > 0, 'no walls were generated');
    assert.ok(built.stats.walledCells > 0);
  });

  await t.test('every wall side face is exactly vertical', () => {
    const built = builtPlateau();
    let sides = 0;
    for (const tri of wallTriangles(built)) {
      const ys = tri.map((p) => p[1]);
      const flat = Math.max(...ys) - Math.min(...ys) < 1e-6;
      if (flat) continue;              // the roof patch
      sides += 1;
      // A vertical face varies in exactly one horizontal axis, never both:
      // if it varied in x and z together it would be a ramp again.
      const dx = Math.max(...tri.map((p) => p[0])) - Math.min(...tri.map((p) => p[0]));
      const dz = Math.max(...tri.map((p) => p[2])) - Math.min(...tri.map((p) => p[2]));
      assert.ok(dx < 1e-6 || dz < 1e-6,
        `face spans both x (${dx}) and z (${dz}), so it is a ramp not a wall`);
    }
    assert.ok(sides > 0, 'the step produced no vertical side faces');
  });

  await t.test('walls span the full step height', () => {
    const built = builtPlateau();
    const ys = wallTriangles(built).flat().map((p) => p[1]);
    assert.equal(Math.min(...ys), 0);
    assert.equal(Math.max(...ys), 10);
  });

  await t.test('no two wall vertices are shared, so normals stay hard', () => {
    // Shared vertices would average roof and wall normals into a soft bevel,
    // and the wall would then shade wrongly under directional light.
    const built = builtPlateau();
    const wallVertexCount = built.stats.vertexCount - built.stats.gridVertexCount;
    assert.equal(wallVertexCount % 4, 0, 'wall vertices should come in quads');
    assert.equal(built.stats.wallTriangleCount, (wallVertexCount / 4) * 2);
  });

  await t.test('the ramp triangles are replaced, not merely supplemented', () => {
    const built = builtPlateau();
    assert.equal(built.stats.replacedTriangles, built.stats.walledCells * 2);
  });
});

test('thresholds', async (t) => {
  await t.test('a gentle slope is left alone', () => {
    const size = 16;
    const heights = new Float32Array(size * size);
    for (let r = 0; r < size; r += 1) {
      for (let c = 0; c < size; c += 1) heights[r * size + c] = c * 0.5;
    }
    const built = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 16, spacing: 1,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    assert.equal(built.stats.walledCells, 0);
  });

  await t.test('gradient, not rise alone, is what rejects terrain', () => {
    // 5 m across a 10 m cell is a real alpine slope and must not be walled,
    // even though the rise comfortably exceeds a 2 m threshold.
    const size = 8;
    const heights = new Float32Array(size * size);
    for (let r = 0; r < size; r += 1) {
      for (let c = 0; c < size; c += 1) heights[r * size + c] = c * 5;
    }
    const built = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 8, spacing: 10,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    assert.equal(built.stats.walledCells, 0);
    // The same rise over a 0.33 m cell is a building and must be walled.
    const tight = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 8, spacing: 0.33,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    assert.ok(tight.stats.walledCells > 0);
  });

  await t.test('disabled by default, and identical to the old output', () => {
    const { heights, width, height } = plateau();
    const base = { heights, width, height, resolution: 16, spacing: 1 };
    const off = buildTerrainGeometry(base);
    const explicit = buildTerrainGeometry({ ...base, walls: { enabled: false } });
    assert.equal(off.stats.wallTriangleCount, 0);
    assert.equal(off.stats.triangleCount, explicit.stats.triangleCount);
    assert.equal(off.terrainIndexCount, off.indices.length);
  });
});

test('exaggeration', async (t) => {
  await t.test('the same cells are walled whatever the exaggeration', () => {
    // The threshold reads true heights, so a cosmetic slider must not make
    // geometry appear or vanish.
    const counts = [0.5, 1, 4, 12].map((exaggeration) => {
      const { heights, width, height } = plateau();
      return buildTerrainGeometry({
        heights, width, height, resolution: 16, spacing: 1, exaggeration,
        walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
      }).stats.walledCells;
    });
    assert.ok(counts[0] > 0, 'the plateau should wall at every exaggeration');
    assert.ok(counts.every((n) => n === counts[0]), `walled cells varied: ${counts}`);
  });

  await t.test('walls are scaled by exaggeration but stay vertical', () => {
    const { heights, width, height } = plateau();
    const built = buildTerrainGeometry({
      heights, width, height, resolution: 16, spacing: 1, exaggeration: 3,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    const ys = wallTriangles(built).flat().map((p) => p[1]);
    assert.equal(Math.max(...ys), 30);
    for (const tri of wallTriangles(built)) {
      const dy = Math.max(...tri.map((p) => p[1])) - Math.min(...tri.map((p) => p[1]));
      if (dy < 1e-6) continue;
      const dx = Math.max(...tri.map((p) => p[0])) - Math.min(...tri.map((p) => p[0]));
      const dz = Math.max(...tri.map((p) => p[2])) - Math.min(...tri.map((p) => p[2]));
      assert.ok(dx < 1e-6 || dz < 1e-6);
    }
  });
});

test('no-data boundaries', async (t) => {
  await t.test('a hole edge produces no walls', () => {
    // Walling missing data would present absence as structure.
    const size = 16;
    const heights = new Float32Array(size * size).fill(0);
    for (let r = 4; r < 10; r += 1) {
      for (let c = 4; c < 10; c += 1) heights[r * size + c] = NaN;
    }
    const built = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 16, spacing: 1,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    assert.equal(built.stats.walledCells, 0);
    assert.equal(built.stats.wallTriangleCount, 0);
  });

  await t.test('a plateau beside a hole walls the plateau, never the hole', () => {
    const size = 20;
    const heights = new Float32Array(size * size).fill(0);
    for (let r = 3; r < 9; r += 1) {
      for (let c = 3; c < 9; c += 1) heights[r * size + c] = 10;
    }
    for (let r = 12; r < 17; r += 1) {
      for (let c = 12; c < 17; c += 1) heights[r * size + c] = NaN;
    }
    const built = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 20, spacing: 1,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0 },
    });
    assert.ok(built.stats.walledCells > 0);
    // Every wall vertex must sit within the plateau's corner of the grid.
    for (const [x, , z] of wallTriangles(built).flat()) {
      assert.ok(x < 0 && z < 0, `wall at ${x},${z} strayed toward the hole`);
    }
  });
});

test('class mask gate, the seam for segmentation', async (t) => {
  await t.test('no mask means wall everything that qualifies', () => {
    const gate = wallClassGate(null, null);
    assert.equal(gate(0), true);
    assert.equal(gate(999), true);
  });

  await t.test('a mask restricts walls to the listed classes', () => {
    const mask = Uint8Array.from([1, 2, 3, 4]);
    const gate = wallClassGate(mask, [2, 4]);
    assert.equal(gate(0), false);
    assert.equal(gate(1), true);
    assert.equal(gate(2), false);
    assert.equal(gate(3), true);
  });

  await t.test('an empty class list walls nothing', () => {
    assert.equal(wallClassGate(Uint8Array.from([1]), [])(0), false);
  });

  await t.test('a Set is accepted as well as an array', () => {
    assert.equal(wallClassGate(Uint8Array.from([7]), new Set([7]))(0), true);
  });

  await t.test('the gate reaches buildTerrainGeometry and suppresses walls', () => {
    const { heights, width, height } = plateau();
    // Class 1 everywhere, and only class 2 may be walled: nothing should be.
    const mask = new Uint8Array(width * height).fill(1);
    const built = buildTerrainGeometry({
      heights, width, height, resolution: 16, spacing: 1,
      walls: {
        enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0,
        classMask: mask, wallClasses: [2],
      },
    });
    assert.equal(built.stats.walledCells, 0);
  });

  await t.test('the gate reads the cell\'s highest corner, not its lowest', () => {
    // A wall belongs to whatever stands up. Marking only the plateau as
    // wallable must still produce walls, even though every edge cell also
    // touches unmarked ground.
    const { heights, width, height } = plateau();
    const mask = new Uint8Array(width * height);
    for (let r = 0; r < height; r += 1) {
      for (let c = 0; c < width; c += 1) {
        mask[r * width + c] = (r >= 5 && r < 11 && c >= 5 && c < 11) ? 2 : 1;
      }
    }
    const built = buildTerrainGeometry({
      heights, width, height, resolution: 16, spacing: 1,
      walls: {
        enabled: true, minRise: 2, minGradient: 2, edgeSpan: 0,
        classMask: mask, wallClasses: [2],
      },
    });
    assert.ok(built.stats.walledCells > 0, 'the roof class should still wall');
  });

  await t.test('defaults describe the no-segmentation fallback', () => {
    assert.equal(WALL_DEFAULTS.classMask, null);
    assert.equal(WALL_DEFAULTS.enabled, false);
    assert.ok(WALL_DEFAULTS.edgeSpan > 0, 'blurred edges are the default case');
  });
});

test('blurred edges, which is what a depth model actually produces', async (t) => {
  /**
   * A plateau whose sides ramp over `bandPx` pixels, like Depth Anything's.
   *
   * @param {number} bandPx Transition width in pixels.
   * @param {number} size Raster size.
   * @param {number} tall Plateau height.
   * @returns {{heights: Float32Array, width: number, height: number}} The raster.
   */
  function blurredPlateau(bandPx, size = 40, tall = 12) {
    const heights = new Float32Array(size * size);
    const mid = size / 2;
    for (let r = 0; r < size; r += 1) {
      for (let c = 0; c < size; c += 1) {
        // Distance outside a centred square, ramped over bandPx.
        const d = Math.max(Math.abs(r - mid), Math.abs(c - mid)) - 8;
        const t = Math.min(Math.max(1 - d / bandPx, 0), 1);
        heights[r * size + c] = tall * t;
      }
    }
    return { heights, width: size, height: size };
  }

  /**
   * @param {number} bandPx Transition width.
   * @param {number} edgeSpan Window width on the ground.
   * @returns {object} The built geometry.
   */
  function buildBlurred(bandPx, edgeSpan) {
    const { heights, width, height } = blurredPlateau(bandPx);
    return buildTerrainGeometry({
      heights, width, height, resolution: 40, spacing: 0.33,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan },
    });
  }

  await t.test('a cell-only test catches far less of a blurred edge', () => {
    // The wider the blur, the less of the rise any single cell can see. This
    // is the measured failure that motivated the window: on scene 01 the
    // largest adjacent-pixel jump in the whole raster is 4.3 m against
    // buildings 12 m tall.
    const cellOnly = buildBlurred(12, 0).stats.walledCells;
    const windowed = buildBlurred(12, 3).stats.walledCells;
    assert.equal(cellOnly, 0, 'a 1 m/px blur should defeat the cell test');
    assert.ok(windowed > 0, 'the window should still find the edge');
  });

  await t.test('a window spanning the band walls the whole edge', () => {
    const cellOnly = buildBlurred(6, 0).stats.walledCells;
    const windowed = buildBlurred(6, 3).stats.walledCells;
    assert.ok(windowed > cellOnly * 1.5,
      `window found ${windowed} cells against the cell test's ${cellOnly}`);
  });

  await t.test('the wall reaches the full plateau height, not part of it', () => {
    const { heights, width, height } = blurredPlateau(6);
    const built = buildTerrainGeometry({
      heights, width, height, resolution: 40, spacing: 0.33,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 3 },
    });
    const ys = wallTriangles(built).flat().map((p) => p[1]);
    assert.ok(Math.max(...ys) > 11, `wall topped out at ${Math.max(...ys)}, not ~12`);
    assert.ok(Math.min(...ys) < 1, `wall bottomed at ${Math.min(...ys)}, not ~0`);
  });

  await t.test('a coarse scene collapses the window and stays unwalled', () => {
    // At 10 m/px a 3 m edge span is sub-cell, so the window is zero and the
    // plain cell test applies -- which is what keeps alpine terrain smooth.
    const size = 40;
    const heights = new Float32Array(size * size);
    for (let r = 0; r < size; r += 1) {
      for (let c = 0; c < size; c += 1) heights[r * size + c] = c * 5;
    }
    const built = buildTerrainGeometry({
      heights, width: size, height: size, resolution: 40, spacing: 10,
      walls: { enabled: true, minRise: 2, minGradient: 2, edgeSpan: 3 },
    });
    assert.equal(built.stats.walledCells, 0);
  });
});

test('windowExtremes', async (t) => {
  await t.test('spreads the extremes over the window', () => {
    const v = Float32Array.from([0, 0, 0, 5, 0, 0, 0]);
    const { min, max } = windowExtremes(v, 7, 1, 1);
    // The peak at index 3 reaches its immediate neighbours and no further.
    assert.deepEqual(Array.from(max), [0, 0, 5, 5, 5, 0, 0]);
    assert.ok(Array.from(min).every((x) => x === 0));
  });

  await t.test('a NaN anywhere in the window poisons the result', () => {
    // Which is what keeps walls away from no-data boundaries.
    const v = Float32Array.from([1, 1, NaN, 1, 1]);
    const { min, max } = windowExtremes(v, 5, 1, 1);
    assert.ok(Number.isNaN(max[1]) && Number.isNaN(max[2]) && Number.isNaN(max[3]));
    assert.ok(Number.isFinite(max[0]) && Number.isFinite(min[4]));
  });
});
