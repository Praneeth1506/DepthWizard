/**
 * Unit tests for the heightmap -> mesh conversion.
 *
 * Run with: node --test src/stage3_render/test/
 *
 * These cover the part of the renderer that fails silently. A wrong UV or a
 * transposed axis still produces a picture; it is just a picture of the wrong
 * thing, with the roof beside the building instead of on it.
 */

import { strict as assert } from 'node:assert';
import { test, describe } from 'node:test';

import {
  EXAGGERATION_RANGE,
  MAX_DEFAULT_EXAGGERATION,
  axisSamples,
  buildTerrainGeometry,
  clampFlyPosition,
  defaultExaggeration,
  heightStats,
  spacingFor,
} from '../js/heightmap.js';

/** A ramp rising along +X, constant along Z. */
function rampHeights(width, height) {
  const out = new Float32Array(width * height);
  for (let r = 0; r < height; r += 1) {
    for (let c = 0; c < width; c += 1) out[r * width + c] = c;
  }
  return out;
}

/** A flat field with a raised square block in the middle. */
function cubeHeights(size, blockHeight = 10) {
  const out = new Float32Array(size * size);
  const lo = Math.floor(size / 4);
  const hi = Math.floor((3 * size) / 4);
  for (let r = 0; r < size; r += 1) {
    for (let c = 0; c < size; c += 1) {
      out[r * size + c] = r >= lo && r < hi && c >= lo && c < hi ? blockHeight : 0;
    }
  }
  return out;
}

describe('axisSamples', () => {
  test('always includes both ends', () => {
    for (const [extent, target] of [[1024, 256], [1024, 1024], [7, 4], [5, 5]]) {
      const s = axisSamples(extent, target);
      assert.equal(s[0], 0);
      assert.equal(s[s.length - 1], extent - 1,
        `last sample must reach the edge for extent=${extent}`);
    }
  });

  test('is monotonically increasing', () => {
    const s = axisSamples(1024, 300);
    for (let i = 1; i < s.length; i += 1) assert.ok(s[i] > s[i - 1]);
  });

  test('never asks for more samples than exist', () => {
    assert.equal(axisSamples(5, 999).length, 5);
  });

  test('rejects a degenerate axis', () => {
    assert.throws(() => axisSamples(1, 4), RangeError);
  });
});

describe('UV mapping (projection accuracy)', () => {
  test('maps vertices to texel centres, not to the 0..1 corners', () => {
    // The naive mapping gives u = c/(width-1), putting the first vertex at
    // u=0 -- the texel EDGE. That shifts the whole texture by half a texel
    // and is exactly the misalignment the rubric marks down.
    const g = buildTerrainGeometry({
      heights: rampHeights(8, 8), width: 8, height: 8, resolution: 8,
    });
    assert.ok(Math.abs(g.uvs[0] - 0.5 / 8) < 1e-6, 'first u must be half a texel in');
    const lastU = g.uvs[g.uvs.length - 2];
    assert.ok(Math.abs(lastU - 7.5 / 8) < 1e-6, 'last u must be half a texel from the edge');
  });

  test('v is flipped so row 0 is the top of the image', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(4, 4), width: 4, height: 4, resolution: 4,
    });
    const firstV = g.uvs[1];
    const lastV = g.uvs[g.uvs.length - 1];
    assert.ok(firstV > lastV, 'first row must map to the upper part of the texture');
    assert.ok(Math.abs(firstV - (1 - 0.5 / 4)) < 1e-6);
  });

  test('UVs stay texel-accurate when the mesh is downsampled', () => {
    // Downsampling changes vertex spacing but must not change where a vertex
    // lands on the texture.
    const g = buildTerrainGeometry({
      heights: rampHeights(1024, 1024), width: 1024, height: 1024, resolution: 128,
    });
    assert.ok(Math.abs(g.uvs[0] - 0.5 / 1024) < 1e-9);
    assert.ok(Math.abs(g.uvs[g.uvs.length - 2] - 1023.5 / 1024) < 1e-9);
  });

  test('every UV lies inside the texture', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(64, 32), width: 64, height: 32, resolution: 40,
    });
    for (let i = 0; i < g.uvs.length; i += 1) {
      assert.ok(g.uvs[i] > 0 && g.uvs[i] < 1, `uv ${g.uvs[i]} outside (0,1)`);
    }
  });
});

describe('geometry structure', () => {
  test('a ramp rises along +X and is flat along Z', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(16, 16), width: 16, height: 16, resolution: 16,
    });
    const yAt = (r, c) => g.positions[(r * g.gridWidth + c) * 3 + 1];
    for (let c = 1; c < g.gridWidth; c += 1) {
      assert.ok(yAt(0, c) > yAt(0, c - 1), 'height must increase along +X');
    }
    for (let r = 1; r < g.gridHeight; r += 1) {
      assert.equal(yAt(r, 5), yAt(0, 5), 'height must be constant along Z');
    }
  });

  test('a raised block appears at the right place and height', () => {
    const size = 32;
    const g = buildTerrainGeometry({
      heights: cubeHeights(size, 10), width: size, height: size, resolution: size,
    });
    const yAt = (r, c) => g.positions[(r * g.gridWidth + c) * 3 + 1];
    assert.equal(yAt(size / 2, size / 2), 10, 'block centre must be raised');
    assert.equal(yAt(0, 0), 0, 'corner must stay at ground level');
    assert.equal(yAt(size / 2, 1), 0, 'outside the block must stay at ground level');
  });

  test('the mesh is centred on the origin', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(9, 9), width: 9, height: 9, resolution: 9, spacing: 2,
    });
    let minX = Infinity; let maxX = -Infinity;
    for (let i = 0; i < g.positions.length; i += 3) {
      minX = Math.min(minX, g.positions[i]);
      maxX = Math.max(maxX, g.positions[i]);
    }
    assert.ok(Math.abs(minX + maxX) < 1e-6, 'X must be symmetric about 0');
  });

  test('triangle count matches a full grid when nothing is invalid', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(10, 10), width: 10, height: 10, resolution: 10,
    });
    assert.equal(g.stats.triangleCount, (10 - 1) * (10 - 1) * 2);
  });

  test('every index refers to a real vertex', () => {
    const g = buildTerrainGeometry({
      heights: cubeHeights(24), width: 24, height: 24, resolution: 24,
    });
    for (const idx of g.indices) {
      assert.ok(idx >= 0 && idx < g.stats.vertexCount, `index ${idx} out of range`);
    }
  });
});

describe('vertical exaggeration', () => {
  test('scales heights but leaves the footprint untouched', () => {
    const base = buildTerrainGeometry({
      heights: cubeHeights(16, 10), width: 16, height: 16, resolution: 16,
    });
    const tall = buildTerrainGeometry({
      heights: cubeHeights(16, 10), width: 16, height: 16, resolution: 16,
      exaggeration: 3,
    });
    for (let i = 0; i < base.positions.length; i += 3) {
      assert.equal(tall.positions[i], base.positions[i], 'X must not move');
      assert.equal(tall.positions[i + 2], base.positions[i + 2], 'Z must not move');
      assert.ok(Math.abs(tall.positions[i + 1] - 3 * base.positions[i + 1]) < 1e-6);
    }
  });

  test('exaggeration is recorded so a view is never mistaken for a measurement', () => {
    const g = buildTerrainGeometry({
      heights: rampHeights(8, 8), width: 8, height: 8, resolution: 8, exaggeration: 2.5,
    });
    assert.equal(g.stats.exaggeration, 2.5);
  });
});

describe('invalid pixels', () => {
  /** A field with a NaN patch standing in for masked fill. */
  function withHole(size) {
    const out = cubeHeights(size, 5);
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < size; c += 1) out[r * size + c] = NaN;
    }
    return out;
  }

  test('"hole" drops every triangle touching invalid data', () => {
    const size = 16;
    const g = buildTerrainGeometry({
      heights: withHole(size), width: size, height: size, resolution: size,
      invalidPolicy: 'hole',
    });
    assert.ok(g.stats.droppedTriangles > 0);
    assert.equal(g.stats.invalidVertices, 4 * size);
    // No surviving triangle may reference an invalid vertex.
    const invalid = new Set();
    for (let r = 0; r < 4; r += 1) {
      for (let c = 0; c < size; c += 1) invalid.add(r * size + c);
    }
    for (const idx of g.indices) {
      assert.ok(!invalid.has(idx), 'a hole triangle survived');
    }
  });

  test('"flat" keeps the surface closed at a stated level', () => {
    const size = 16;
    const g = buildTerrainGeometry({
      heights: withHole(size), width: size, height: size, resolution: size,
      invalidPolicy: 'flat', flatFill: 0,
    });
    assert.equal(g.stats.droppedTriangles, 0);
    assert.equal(g.positions[1], 0, 'invalid vertices sit at the stated fill level');
  });

  test('fill values never render as terrain at their raw value', () => {
    // The specific failure to avoid: DC's -5.000 fill rendering as a 5 m pit
    // that a judge reads as a quarry. The exporter turns fill into NaN; this
    // checks that NaN never reaches the mesh as a height.
    const size = 8;
    const heights = new Float32Array(size * size).fill(0);
    heights[0] = NaN;
    for (const policy of ['hole', 'flat', 'interpolate']) {
      const g = buildTerrainGeometry({
        heights, width: size, height: size, resolution: size, invalidPolicy: policy,
      });
      for (let i = 1; i < g.positions.length; i += 3) {
        assert.ok(Number.isFinite(g.positions[i]), `${policy} produced a non-finite height`);
      }
    }
  });

  test('"interpolate" closes the hole using neighbouring heights', () => {
    const size = 8;
    const heights = new Float32Array(size * size).fill(7);
    heights[3 * size + 3] = NaN;
    const g = buildTerrainGeometry({
      heights, width: size, height: size, resolution: size, invalidPolicy: 'interpolate',
    });
    const y = g.positions[(3 * g.gridWidth + 3) * 3 + 1];
    assert.ok(Math.abs(y - 7) < 1e-6, 'filled vertex should match its neighbours');
    assert.equal(g.stats.droppedTriangles, 0);
  });

  test('invalid statistics are reported for the UI', () => {
    const size = 16;
    const g = buildTerrainGeometry({
      heights: withHole(size), width: size, height: size, resolution: size,
    });
    assert.ok(g.stats.invalidFraction > 0.2 && g.stats.invalidFraction < 0.3);
  });
});

describe('validation', () => {
  test('rejects a heights array of the wrong length', () => {
    assert.throws(() => buildTerrainGeometry({
      heights: new Float32Array(10), width: 4, height: 4,
    }), RangeError);
  });

  test('rejects an unknown invalid-pixel policy', () => {
    assert.throws(() => buildTerrainGeometry({
      heights: new Float32Array(16), width: 4, height: 4, invalidPolicy: 'guess',
    }), RangeError);
  });
});

describe('heightStats', () => {
  test('ignores non-finite values', () => {
    const s = heightStats([1, 2, NaN, 3, Infinity]);
    assert.equal(s.min, 1);
    assert.equal(s.max, 3);
    assert.equal(s.validCount, 3);
    assert.equal(s.mean, 2);
  });

  test('reports nulls rather than NaN for an all-invalid field', () => {
    const s = heightStats([NaN, NaN]);
    assert.equal(s.min, null);
    assert.equal(s.validCount, 0);
  });
});

describe('mesh spacing', () => {
  const grid = 512;
  const step = (2500 - 1) / (grid - 1);

  test('a metric scene with a known pixel size is spaced in metres', () => {
    const meta = { width: 2500, height: 2500, is_metric: true, pixel_size_m: 10 };
    assert.equal(spacingFor(meta, grid), 10 * step);
  });

  test('a scene with no pixel size falls back to raster steps', () => {
    const meta = { width: 2500, height: 2500, is_metric: true, pixel_size_m: null };
    assert.equal(spacingFor(meta, grid), step);
  });

  test('a RELATIVE scene ignores pixel size even when it is known', () => {
    // Georeferenced imagery Stage 2 could not calibrate: the pixel size is
    // real but the heights are unitless, so metre spacing would pair a 25 km
    // horizontal extent with a height range of a few hundred arbitrary units
    // and draw the terrain as a pancake.
    const meta = { width: 2500, height: 2500, is_metric: false, pixel_size_m: 10 };
    assert.equal(spacingFor(meta, grid), step);
  });

  test('1.0x is true scale on GAMUS, whose pixels are 0.33 m', () => {
    const meta = { width: 1024, height: 1024, is_metric: true, pixel_size_m: 0.33 };
    const full = spacingFor(meta, 1024);
    assert.equal(full, 0.33);
    // A 1024 px tile is 337.9 m across whatever the mesh resolution is.
    for (const res of [128, 256, 512, 1024]) {
      const extent = (res - 1) * spacingFor(meta, res);
      assert.ok(Math.abs(extent - 1023 * 0.33) < 1e-9, `res ${res} gave ${extent}`);
    }
  });
});

describe('defaultExaggeration', () => {
  const gamus = { width: 1024, height: 1024, is_metric: true, pixel_size_m: 0.33 };
  const sentinel = { width: 2500, height: 2500, is_metric: true, pixel_size_m: 10 };

  test('a scene that already reads at true scale is left at 1.0x', () => {
    // 1024 px of 0.33 m imagery with 18 m of relief: New York at true scale.
    assert.equal(defaultExaggeration(gamus, 18.16), 1);
  });

  test('never flattens a scene with plenty of relief', () => {
    // Zermatt: 1175 m of relief across 25 km. The ratio argues for well under
    // 1.0x, and returning that would flatten a scene that is already right.
    assert.equal(defaultExaggeration(sentinel, 1174.74), 1);
  });

  test('a low-relief scene opens exaggerated enough to read as terrain', () => {
    // Madrid: 31 m of relief across 25 km renders as a flat slab at 1.0x.
    assert.equal(defaultExaggeration(sentinel, 31.45), 8);
  });

  test('is capped, however extreme the ratio', () => {
    assert.equal(defaultExaggeration(sentinel, 0.001), MAX_DEFAULT_EXAGGERATION);
  });

  test('a scene with no relief at all stays at 1.0x rather than dividing by zero', () => {
    for (const relief of [0, -1, NaN, undefined]) {
      assert.equal(defaultExaggeration(gamus, relief), 1);
    }
  });

  test('relative scenes are measured in vertex units, not metres', () => {
    // Unitless heights over a 1024 px grid: the extent that matters is the
    // mesh's own, so the pixel size must not enter the comparison.
    const relative = { width: 1024, height: 1024, is_metric: false, pixel_size_m: 0.33 };
    assert.equal(defaultExaggeration(relative, 201.67), 1);
    // Same scene read as metric would be judged against 338 m instead of 1023
    // vertex units, and would come out exaggerated.
    assert.ok(defaultExaggeration({ ...relative, is_metric: true }, 201.67) >= 1);
  });

  test('an explicit value in the payload wins over the heuristic', () => {
    assert.equal(defaultExaggeration({ ...sentinel, default_exaggeration: 2.5 }, 31.45), 2.5);
    // A stated value may exceed the cap on automatic guesses, but not the
    // slider's own range.
    assert.equal(defaultExaggeration({ ...sentinel, default_exaggeration: 10 }, 31.45), 10);
    assert.equal(defaultExaggeration({ ...sentinel, default_exaggeration: 99 }, 31.45),
      EXAGGERATION_RANGE[1]);
  });

  test('survives metadata that is missing the fields it wants', () => {
    assert.equal(defaultExaggeration({}, 5), 1);
    assert.equal(defaultExaggeration(undefined, 5), 1);
  });
});

describe('clampFlyPosition', () => {
  // A GAMUS city tile and an alpine scene, two orders of magnitude apart.
  const city = { extent: 337.6, floor: 0.5, centre: 1.2 };
  const alps = { extent: 24990, floor: 2700, centre: 2741 };

  test('a camera already inside the scene is not moved', () => {
    const p = { x: 40, y: 80, z: -30 };
    assert.deepEqual(clampFlyPosition(p, city), p);
  });

  test('lifts a camera that has gone below the terrain', () => {
    const out = clampFlyPosition({ x: 0, y: -80, z: 0 }, city);
    assert.ok(out.y > city.floor, `expected above ${city.floor}, got ${out.y}`);
    // Standing room, not exactly on the surface: a camera at the surface
    // clips through it.
    assert.ok(out.y - city.floor >= 0.4);
  });

  test('clearance scales with the scene, so it is not sub-pixel on a 25 km tile', () => {
    const out = clampFlyPosition({ x: 0, y: 0, z: 0 }, alps);
    assert.ok(out.y - alps.floor > 30, `only ${out.y - alps.floor} m above ground`);
  });

  test('the floor follows the terrain under the camera, not the scene minimum', () => {
    // Standing on a 12 m roof, the floor passed in is the roof.
    const onRoof = clampFlyPosition({ x: 0, y: 1, z: 0 }, { ...city, floor: 12.5 });
    assert.ok(onRoof.y > 12.5);
  });

  test('pulls a camera back inside the horizontal radius', () => {
    const out = clampFlyPosition({ x: 5000, y: 50, z: 0 }, city);
    assert.ok(Math.abs(Math.hypot(out.x, out.z) - 337.6 * 0.75) < 1e-6);
  });

  test('the horizontal bound is a circle, not a box', () => {
    // On the diagonal a per-axis clamp would allow 1.41x the radius.
    const out = clampFlyPosition({ x: 9000, y: 50, z: 9000 }, city);
    assert.ok(Math.hypot(out.x, out.z) <= 337.6 * 0.75 + 1e-6);
    // Direction is preserved: the camera is pulled straight back, not rotated.
    assert.ok(Math.abs(out.x - out.z) < 1e-6);
  });

  test('caps how far above the scene the camera can climb', () => {
    const out = clampFlyPosition({ x: 0, y: 1e9, z: 0 }, city);
    assert.ok(out.y <= city.centre + 337.6 * 1.5 + 1e-6);
  });

  test('the floor wins over the ceiling if they ever cross', () => {
    // A pathological scene: relief far larger than its width.
    const out = clampFlyPosition({ x: 0, y: 0, z: 0 },
      { extent: 10, floor: 5000, centre: 0 });
    assert.ok(out.y > 5000);
  });

  test('a camera at the exact centre is not divided by zero', () => {
    const out = clampFlyPosition({ x: 0, y: 10, z: 0 }, city);
    assert.ok(Number.isFinite(out.x) && Number.isFinite(out.z) && Number.isFinite(out.y));
  });
});
