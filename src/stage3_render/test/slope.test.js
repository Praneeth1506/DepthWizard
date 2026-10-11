/**
 * Slope and aspect, against surfaces whose answer is known by construction.
 *
 * The point of most of these is that a plane at a stated angle must read back
 * as that angle: a sign error, a transposed axis or a stencil measured in the
 * wrong unit all survive eyeballing a colour map and none of them survive a
 * 30-degree plane.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { MEASURE_OK, localGradient } from '../js/measure.js';
import {
  GRADIENT_HALF_SPAN_M, SLOPE_CLASSES, SMOOTHING_M, cellSizes, correlationNote,
  describeAspect,
  hasCompassNorth, slopeAt, slopeAvailability, slopeCaveat, slopeClass,
  slopeField, slopeLegend, smoothHeights, stencilFor,
} from '../js/slope.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

/** A north-up metric scene of the given size and cell. */
const sceneMeta = (size, pixel = 1, extra = {}) => ({
  width: size, height: size, pixel_size_m: pixel, is_metric: true, ...extra,
});

/**
 * Build a grid from a function of (col, row).
 *
 * @param {number} size Raster size.
 * @param {Function} fn Height at (col, row).
 * @returns {Float32Array} The grid.
 */
function grid(size, fn) {
  const out = new Float32Array(size * size);
  for (let r = 0; r < size; r += 1) {
    for (let c = 0; c < size; c += 1) out[r * size + c] = fn(c, r);
  }
  return out;
}

test('a flat plane is zero degrees everywhere', () => {
  const meta = sceneMeta(40);
  const flat = smoothHeights(grid(40, () => 12.5), meta);
  for (const cell of [{ col: 10, row: 10 }, { col: 20, row: 31 }, { col: 33, row: 7 }]) {
    const g = slopeAt(flat, meta, cell);
    assert.equal(g.status, MEASURE_OK);
    assert.ok(Math.abs(g.degrees) < 1e-6, `got ${g.degrees} at ${cell.col},${cell.row}`);
  }
});

test('planes read back at the angle they were built at', () => {
  for (const angle of [10, 30, 45]) {
    const meta = sceneMeta(60);
    const slope = Math.tan((angle * Math.PI) / 180);
    const plane = smoothHeights(grid(60, (c) => c * slope), meta);
    const g = slopeAt(plane, meta, { col: 30, row: 30 });
    assert.ok(Math.abs(g.degrees - angle) < 1e-4,
      `${angle}° plane read back as ${g.degrees}`);
  }
});

test('a plane tilted along both axes still reads back correctly', () => {
  const meta = sceneMeta(60);
  // 3-4-5: rise 3 east and 4 south per 10 across gives atan(5/10).
  const plane = smoothHeights(grid(60, (c, r) => 0.3 * c + 0.4 * r), meta);
  const g = slopeAt(plane, meta, { col: 30, row: 30 });
  const expected = (Math.atan(Math.hypot(0.3, 0.4)) * 180) / Math.PI;
  assert.ok(Math.abs(g.degrees - expected) < 1e-4, `${g.degrees} vs ${expected}`);
});

test('a ridge faces away from its crest on both sides', () => {
  const meta = sceneMeta(80);
  // A north-south ridge along the middle column: downhill is east on one
  // side and west on the other.
  const ridge = smoothHeights(grid(80, (c) => 20 - Math.abs(c - 40) * 0.5), meta);
  const east = describeAspect(slopeAt(ridge, meta, { col: 55, row: 40 }).aspectDegrees, meta);
  const west = describeAspect(slopeAt(ridge, meta, { col: 25, row: 40 }).aspectDegrees, meta);
  assert.match(east.text, /image right/);
  assert.match(west.text, /image left/);
  assert.equal(east.compass, false, 'no CRS, so no compass direction');
});

test('a cone drains outward in every direction', () => {
  const meta = sceneMeta(80);
  const cone = smoothHeights(
    grid(80, (c, r) => Math.max(0, 30 - Math.hypot(c - 40, r - 40) * 0.6)), meta);
  const cases = [
    [{ col: 60, row: 40 }, /image right/],
    [{ col: 20, row: 40 }, /image left/],
    [{ col: 40, row: 60 }, /image bottom/],
    [{ col: 40, row: 20 }, /image top/],
  ];
  for (const [cell, expected] of cases) {
    const g = slopeAt(cone, meta, cell);
    assert.match(describeAspect(g.aspectDegrees, meta).text, expected,
      `at ${cell.col},${cell.row}`);
    assert.ok(g.degrees > 5, `cone flank should be steep, got ${g.degrees}`);
  }
  // Its apex is flat.
  assert.ok(slopeAt(cone, meta, { col: 40, row: 40 }).degrees < 2);
});

test('vertical exaggeration cannot change a slope', () => {
  // Exaggeration lives in the renderer and never touches the stored grid, so
  // the proof is that nothing here takes it as an argument -- but a scene
  // whose heights were scaled would read differently, which is the mistake
  // this guards against.
  const meta = sceneMeta(40);
  const plane = grid(40, (c) => c * Math.tan((20 * Math.PI) / 180));
  const once = slopeAt(smoothHeights(plane, meta), meta, { col: 20, row: 20 }).degrees;
  const exaggerated = grid(40, (c) => 8 * c * Math.tan((20 * Math.PI) / 180));
  const scaled = slopeAt(smoothHeights(exaggerated, meta), meta, { col: 20, row: 20 }).degrees;
  assert.ok(Math.abs(once - 20) < 1e-4);
  assert.ok(scaled > 70, 'scaling the heights must change the angle, or this proves nothing');
  // The viewer passes the stored grid, never the exaggerated one.
  assert.equal(slopeAt.length, 3, 'slopeAt takes no exaggeration, by design');
});

test('the smoothing scale is in metres, so resolution does not change the answer', () => {
  const angle = 25;
  const tan = Math.tan((angle * Math.PI) / 180);
  // The same 60 m of ground at 1 m and at 0.25 m per pixel.
  const coarse = sceneMeta(60, 1);
  const fine = sceneMeta(240, 0.25);
  const a = slopeAt(smoothHeights(grid(60, (c) => c * 1 * tan), coarse),
    coarse, { col: 30, row: 30 }).degrees;
  const b = slopeAt(smoothHeights(grid(240, (c) => c * 0.25 * tan), fine),
    fine, { col: 120, row: 120 }).degrees;
  assert.ok(Math.abs(a - b) < 0.01, `${a} vs ${b} on the same ground`);
  assert.equal(stencilFor(coarse), GRADIENT_HALF_SPAN_M / 1);
  assert.equal(stencilFor(fine), GRADIENT_HALF_SPAN_M / 0.25);
});

test('smoothing never touches the stored heights', () => {
  const meta = sceneMeta(30);
  const original = grid(30, (c, r) => (c * 7 + r * 3) % 11);
  const copy = Float32Array.from(original);
  const smoothed = smoothHeights(original, meta);
  assert.deepEqual(Array.from(original), Array.from(copy), 'source grid was modified');
  assert.notDeepEqual(Array.from(smoothed), Array.from(original));
});

test('no-data survives smoothing as no-data, and does not drag neighbours down', () => {
  const meta = sceneMeta(30);
  const holed = grid(30, (c, r) => ((c >= 14 && c <= 16 && r >= 14 && r <= 16) ? NaN : 50));
  const smoothed = smoothHeights(holed, meta);
  assert.ok(Number.isNaN(smoothed[15 * 30 + 15]) || smoothed[15 * 30 + 15] === 50);
  // A cell well clear of the hole keeps its value rather than being pulled
  // toward a zero that was never there.
  assert.ok(Math.abs(smoothed[5 * 30 + 5] - 50) < 1e-6);
});

test('a rectangular cell is refused rather than mispainted', () => {
  const square = sceneMeta(40, 10, {
    georeferencing: { crs: 'EPSG:32632', transform: [10, 0, 0, 0, -10, 0] } });
  assert.equal(slopeAvailability(square).available, true);
  assert.equal(cellSizes(square).square, true);

  const oblong = sceneMeta(40, 10, {
    georeferencing: { crs: 'EPSG:32632', transform: [10, 0, 0, 0, -25, 0] } });
  const verdict = slopeAvailability(oblong);
  assert.equal(verdict.available, false);
  assert.match(verdict.reason, /10 by 25 m/);
  assert.equal(cellSizes(oblong).square, false);
});

test('a relative scene gets no slope and no degrees', () => {
  const relative = { width: 40, height: 40, pixel_size_m: 0.33, is_metric: false };
  const verdict = slopeAvailability(relative);
  assert.equal(verdict.available, false);
  assert.match(verdict.reason, /relative depth/);
  assert.doesNotMatch(verdict.reason, /\d+(\.\d+)?\s*°/);
  const field = slopeField(smoothHeights(grid(40, () => 5), relative), relative);
  assert.ok(field.classes.every((c) => c === -1), 'a relative scene got slope classes');
  assert.ok(field.degrees.every((d) => Number.isNaN(d)));
});

test('a scene with no ground sample distance is refused too', () => {
  const unknown = { width: 40, height: 40, pixel_size_m: null, is_metric: true };
  const verdict = slopeAvailability(unknown);
  assert.equal(verdict.available, false);
  assert.match(verdict.reason, /ground sample distance/);
});

test('compass directions need a north-up CRS, and nothing else gets one', () => {
  const northUp = sceneMeta(40, 10, {
    georeferencing: { crs: 'EPSG:32632', transform: [10, 0, 0, 0, -10, 0] } });
  assert.equal(hasCompassNorth(northUp), true);
  assert.equal(hasCompassNorth(sceneMeta(40)), false);
  assert.equal(hasCompassNorth(sceneMeta(40, 10, {
    georeferencing: { crs: 'EPSG:32632', transform: [10, 2, 0, 3, -10, 0] } })), false,
  'a rotated transform has no simple north');

  // Downhill toward +row is south on a north-up scene.
  const south = describeAspect(90 + 180, northUp);
  assert.equal(south.compass, true);
  assert.match(south.text, /south/);
  assert.ok(Math.abs(south.bearing - 180) < 1);
  // The same gradient on an unreferenced scene names the picture, not a bearing.
  const relative = describeAspect(90 + 180, sceneMeta(40));
  assert.equal(relative.compass, false);
  assert.equal(relative.bearing, null);
  assert.doesNotMatch(relative.text, /north|south|east|west|°/);
});

test('classes, legend and the caveat line up with each other', () => {
  assert.equal(slopeClass(0), 0);
  assert.equal(slopeClass(4.9), 0);
  assert.equal(slopeClass(5), 1);
  assert.equal(slopeClass(44.9), 3);
  assert.equal(slopeClass(80), SLOPE_CLASSES.length - 1);
  const legend = slopeLegend(15);
  assert.equal(legend.length, SLOPE_CLASSES.length);
  assert.deepEqual(legend.map((r) => r.dimmed), [true, true, false, false, false]);
  assert.match(slopeCaveat(), /has not been checked against a surveyed slope/);
  assert.doesNotMatch(slopeCaveat(), /\d/, 'the caveat must not carry a figure');
});

test('the overlay and the click readout are the same number, by construction', () => {
  const meta = sceneMeta(60);
  const bumpy = grid(60, (c, r) => 8 * Math.sin(c / 6) + 5 * Math.cos(r / 4) + c * 0.2);
  const smoothed = smoothHeights(bumpy, meta);
  const field = slopeField(smoothed, meta);
  for (const cell of [{ col: 20, row: 20 }, { col: 31, row: 44 }, { col: 50, row: 12 }]) {
    const readout = slopeAt(smoothed, meta, cell);
    const painted = field.degrees[cell.row * meta.width + cell.col];
    // Float32 precision, because the field is stored as float32 to keep a
    // 1024x1024 scene to 4 MB. The two are the same computation.
    assert.ok(Math.abs(readout.degrees - painted) < 1e-4,
      `readout ${readout.degrees} vs overlay ${painted}`);
    assert.equal(field.classes[cell.row * meta.width + cell.col],
      slopeClass(readout.degrees));
    // And both are measure.js's own definition, on the smoothed grid.
    const direct = localGradient(cell, smoothed, meta, stencilFor(meta));
    assert.equal(readout.degrees, direct.degrees);
  }
});

test('a subsampled field still matches the readout at the cells it sampled', () => {
  const meta = sceneMeta(64);
  const smoothed = smoothHeights(grid(64, (c, r) => c * 0.3 + r * 0.1), meta);
  const field = slopeField(smoothed, meta, 4);
  // The cell a block was sampled at: the centre of the block starting at 16.
  const cell = { col: 18, row: 18 };
  assert.ok(Math.abs(field.degrees[cell.row * 64 + cell.col]
    - slopeAt(smoothed, meta, cell).degrees) < 1e-4);
  // The interior is filled; a border narrower than the stencil has no slope
  // to report, and is left unclassified rather than guessed at.
  // A block is filled from one sample at its centre, so a block whose centre
  // falls in the stencil's border goes unfilled: the margin is the border
  // plus at most one block.
  const border = stencilFor(meta) + 4;
  let interior = 0;
  for (let r = border; r < 64 - border; r += 1) {
    for (let c = border; c < 64 - border; c += 1) {
      assert.ok(field.classes[r * 64 + c] >= 0, `unfilled interior cell ${c},${r}`);
      interior += 1;
    }
  }
  assert.ok(interior > 2000);
  assert.equal(field.classes[0], -1, 'the border must stay unclassified');
});

/**
 * Every scene.json on disk.
 *
 * @returns {{dir: string, meta: object}[]} Scenes found.
 */
function scenesOnDisk() {
  const roots = [path.join(ROOT, 'src/stage3_render/scenes'),
    path.join(ROOT, 'demo_data/scenes')];
  const found = [];
  roots.filter((r) => fs.existsSync(r)).forEach((root) => {
    fs.readdirSync(root, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .forEach((e) => {
        const file = path.join(root, e.name, 'scene.json');
        if (fs.existsSync(file)) {
          found.push({ dir: path.relative(ROOT, path.dirname(file)),
            meta: JSON.parse(fs.readFileSync(file, 'utf8')) });
        }
      });
  });
  return found;
}

test('sweep: every scene gets the slope treatment its units and CRS allow', () => {
  const scenes = scenesOnDisk();
  assert.ok(scenes.length >= 4, `only ${scenes.length} scene.json found`);
  let metric = 0;
  let refused = 0;
  let compass = 0;

  scenes.forEach(({ dir, meta }) => {
    const verdict = slopeAvailability(meta);
    const aspect = describeAspect(45, meta);
    if (meta.is_metric && meta.pixel_size_m > 0) {
      metric += 1;
      assert.equal(verdict.available, true, `${dir}: metric scene refused`);
    } else {
      refused += 1;
      assert.equal(verdict.available, false, `${dir}: non-metric scene offered slope`);
      assert.ok(verdict.reason.length > 0, `${dir}: refused with no reason`);
      assert.doesNotMatch(verdict.reason, /\d+(\.\d+)?\s*°/,
        `${dir}: printed degrees on a scene that has none`);
    }
    if (meta.georeferencing && meta.georeferencing.crs) {
      compass += 1;
      assert.equal(aspect.compass, true, `${dir}: georeferenced but no compass aspect`);
      assert.match(aspect.text, /north|south|east|west/, dir);
    } else {
      assert.equal(aspect.compass, false, `${dir}: compass bearing without a CRS`);
      assert.match(aspect.text, /image/, dir);
      assert.doesNotMatch(aspect.text, /north|south|east|west/, dir);
    }
  });
  assert.ok(metric > 0 && refused > 0 && compass > 0,
    `sweep saw ${metric} metric, ${refused} refused, ${compass} georeferenced`);
});

test('the module names no dataset, city or sensor', () => {
  const source = fs.readFileSync(path.join(ROOT, 'src/stage3_render/js/slope.js'), 'utf8');
  const code = source.replace(/\/\*\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
  ['GAMUS', 'NYC', 'PHL', 'LiDAR', 'Sentinel', 'Zermatt', 'Madrid']
    .forEach((token) => assert.ok(!code.includes(token), `${token} is hardcoded`));
  assert.ok(SMOOTHING_M > 0);
});

test('a scene shows its recorded correlation, and only if it recorded one', () => {
  const withNumber = correlationNote({
    accuracy_context: { height_correlation: { value: 0.24 } } });
  assert.match(withNumber, /Recorded agreement between reconstructed and reference heights/);
  assert.match(withNumber, /0\.24 \(1\.0 would be perfect\)/);
  assert.match(withNumber, /relief, and therefore slope, is likely understated/);
  // No verdict, no threshold: the number is shown and the reader judges.
  assert.doesNotMatch(withNumber, /poor|bad|unreliable|fails|too low/i);

  assert.equal(correlationNote({ accuracy_context: { rmse: 4 } }), null);
  assert.equal(correlationNote({}), null);
  assert.equal(correlationNote(null), null);
});

test('sweep: the correlation sentence appears exactly where a figure is recorded', () => {
  const scenes = scenesOnDisk();
  let withCorrelation = 0;
  let without = 0;
  scenes.forEach(({ dir, meta }) => {
    const recorded = ((meta.accuracy_context || {}).height_correlation || {}).value;
    const note = correlationNote(meta);
    if (Number.isFinite(recorded)) {
      withCorrelation += 1;
      assert.ok(note, `${dir}: records ${recorded} but shows no sentence`);
      // The figure printed is the figure recorded, not a rounding of it.
      assert.ok(note.includes(String(recorded)),
        `${dir}: printed something other than ${recorded} -- "${note}"`);
    } else {
      without += 1;
      assert.equal(note, null, `${dir}: invented a correlation sentence`);
    }
  });
  assert.ok(withCorrelation > 0 && without > 0,
    `sweep saw ${withCorrelation} with a correlation and ${without} without`);
});
