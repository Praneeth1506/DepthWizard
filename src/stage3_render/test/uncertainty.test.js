/**
 * The uncertainty display may only say what the measured file says.
 *
 * Two kinds of test here: fixtures for the shapes the pipeline produces, and a
 * sweep over every scene.json and the real class_error.json on disk, which is
 * what catches a scene whose provenance stops matching the data.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  NO_TINT, RAMP, caveats, cityForScene, classError, classNames,
  coverageLine, errorDisplay, measurementContext, provenanceLine, rampColour,
  sceneCaveats,
} from '../js/uncertainty.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const DATA_FILE = path.join(ROOT, 'src/stage3_render/data/class_error.json');
const DATA = JSON.parse(fs.readFileSync(DATA_FILE, 'utf8'));

/** A minimal scene whose filename places it in a measured city. */
const NYC_SCENE = {
  is_metric: true,
  provenance: { source_filename: 'NYC_22836.png' },
  land_cover: { source: 'model' },
};

/** Class ids 1..6, as the mask stores them. */
const ALL_CLASSES = [1, 2, 3, 4, 5, 6];

test('the ramp is one hue, light to dark, and monotone in lightness', () => {
  const lightness = RAMP.map(([r, g, b]) => 0.299 * r + 0.587 * g + 0.114 * b);
  for (let i = 1; i < lightness.length; i += 1) {
    assert.ok(lightness[i] < lightness[i - 1],
      `stop ${i} is not darker than ${i - 1}`);
  }
  // Single hue: every stop is bluer than it is green, and green never leads.
  RAMP.forEach(([r, g, b]) => assert.ok(b >= r && b > g, `[${r},${g},${b}] is off-hue`));
  assert.deepEqual(rampColour(0), RAMP[0]);
  assert.deepEqual(rampColour(1), RAMP[RAMP.length - 1]);
  assert.deepEqual(rampColour(-5), RAMP[0], 'out of range must clamp');
  assert.deepEqual(rampColour(NaN), RAMP[0]);
});

test('a unitless scene gets no values, no metres and a plain statement', () => {
  const display = errorDisplay(
    { is_metric: false, provenance: { source_filename: 'DC_46_32.png' } },
    DATA, { hasMask: true, classesPresent: ALL_CLASSES },
  );
  assert.equal(display.available, false);
  assert.equal(display.entries.length, 0);
  assert.doesNotMatch(display.reason, /\d/, 'a relative scene must show no numbers');
  // Saying "never scored in metres" is the point; printing "4.2 m" is the sin.
  assert.doesNotMatch(display.reason, /\d+(\.\d+)?\s*m\b/);
  assert.match(display.reason, /relative depth/);
});

test('no mask: the control explains why, using the scene\'s own reason', () => {
  const display = errorDisplay(
    { is_metric: true, land_cover: { reason: 'Segmentation disabled — 10 m/px is coarse.' } },
    DATA, { hasMask: false, classesPresent: [] },
  );
  assert.equal(display.available, false);
  assert.match(display.reason, /Segmentation disabled/);
});

test('no data file: nothing is shown and nothing is invented', () => {
  const display = errorDisplay(NYC_SCENE, null, { hasMask: true, classesPresent: ALL_CLASSES });
  assert.equal(display.available, false);
  assert.match(display.reason, /No measured validation results/);
  assert.equal(display.entries.length, 0);
});

test('a scene in a measured city reads that city, and says the figures are not its own', () => {
  const display = errorDisplay(NYC_SCENE, DATA, { hasMask: true, classesPresent: ALL_CLASSES });
  assert.equal(display.city, 'NYC');
  assert.equal(display.borrowed, false);
  assert.equal(display.borrowedNote, null);
  assert.match(display.provenance, /NYC/);
  assert.match(display.provenance, /not from it/);
  display.entries.filter((e) => !e.insufficient).forEach((entry) => {
    const truth = DATA.per_city.NYC.per_class[entry.name];
    assert.ok(truth, `${entry.name} is not in the data file`);
    assert.equal(entry.rmse, truth.rmse);
    assert.equal(entry.bias, truth.bias);
    assert.equal(entry.n, truth.n_pixels);
  });
});

test('a scene outside the measured cities is marked borrowed, in words', () => {
  const display = errorDisplay(
    { is_metric: true, provenance: { source_filename: 'zermatt_s2.tif' } },
    DATA, { hasMask: true, classesPresent: ALL_CLASSES },
  );
  assert.equal(display.city, Object.keys(DATA.per_city)[0]);
  assert.equal(display.borrowed, true);
  assert.match(display.borrowedNote, /borrowed and unvalidated/);
  assert.equal(display.borrowedNote, DATA.provenance.caveats.borrowed_region);
});

test('a class below the coverage floor shows no number anywhere', () => {
  // A fixture, not the real file: the measured split currently has coverage
  // for every class, and this behaviour must stay tested when it does.
  const data = {
    per_city: {
      TEST: {
        per_class: { building: { rmse: 3, mae: 2, bias: -0.5, n_pixels: 500000 } },
        insufficient_coverage: {
          water: { n_pixels: 470, n_tiles_containing: 1,
            reason: 'below the 100,000-pixel minimum for a reportable per-class metric' },
        },
      },
    },
    provenance: { cities: ['TEST'], class_names: { 3: 'building', 4: 'water' },
      caveats: DATA.provenance.caveats, coverage: DATA.provenance.coverage },
  };
  const display = errorDisplay(
    { is_metric: true, provenance: { source_filename: 'TEST_1.png' } },
    data, { hasMask: true, classesPresent: [3, 4] },
  );
  const water = display.entries.find((e) => e.name === 'water');
  assert.equal(water.insufficient, true);
  assert.equal(water.rmse, undefined);
  assert.equal(water.colour, NO_TINT, 'a withheld class must not be tinted at all');
  const context = measurementContext(display, water.id);
  assert.match(context.lines[0], /not enough validation data/);
  assert.doesNotMatch(context.lines.join(' '), /\d+\.\d+ m/);
});

test('whatever the measured file withholds, the display withholds too', () => {
  Object.entries(DATA.per_city).forEach(([city, block]) => {
    const names = Object.entries(DATA.provenance.class_names);
    Object.keys(block.insufficient_coverage).forEach((cls) => {
      const id = Number((names.find(([, name]) => name === cls) || [])[0]);
      const display = errorDisplay(
        { is_metric: true, provenance: { source_filename: `${city}_1.png` } },
        DATA, { hasMask: true, classesPresent: [id] },
      );
      const entry = display.entries[0];
      assert.equal(entry.insufficient, true, `${city} ${cls}`);
      assert.equal(entry.colour, NO_TINT, `${city} ${cls}`);
    });
  });
});

test('measurement context quotes the measured figure and the signed bias', () => {
  const display = errorDisplay(NYC_SCENE, DATA, { hasMask: true, classesPresent: ALL_CLASSES });
  const building = display.entries.find((e) => e.name === 'building');
  const context = measurementContext(display, building.id);
  const truth = DATA.per_city.NYC.per_class.building;
  assert.equal(context.name, 'building');
  assert.ok(context.lines[0].includes(truth.rmse.toFixed(2)));
  assert.match(context.lines[0], /RMSE over [\d,]+ validated pixels in NYC/);
  assert.ok(context.lines[1].includes(truth.bias.toFixed(2)));
  assert.match(context.lines[1], truth.bias < 0 ? /reads low/ : /reads high/);
  // Never a tolerance, never a coverage claim.
  context.lines.forEach((line) => {
    assert.doesNotMatch(line, /±/);
    assert.doesNotMatch(line, /confiden|interval|95%/i);
  });
});

test('an unknown class says so rather than borrowing a neighbour\'s number', () => {
  const display = errorDisplay(NYC_SCENE, DATA, { hasMask: true, classesPresent: [3] });
  const context = measurementContext(display, 0);
  assert.match(context.name, /unknown/);
  assert.deepEqual(context.lines, []);
});

test('caveats come from the file, and a missing key is skipped not faked', () => {
  assert.deepEqual(caveats(DATA, ['capture_time']),
    [DATA.provenance.caveats.capture_time]);
  assert.deepEqual(caveats(DATA, ['no_such_caveat']), []);
  assert.deepEqual(caveats(null, ['capture_time']), []);
  const display = errorDisplay(NYC_SCENE, DATA, { hasMask: true, classesPresent: ALL_CLASSES });
  display.caveats.forEach((sentence) => {
    assert.ok(Object.values(DATA.provenance.caveats).includes(sentence),
      `"${sentence}" is not in the data file`);
  });
  // The per-class caveats qualify per-class figures. The two sentences about
  // what a scene-wide number cannot tell you go beside that number instead.
  assert.ok(!display.caveats.includes(DATA.provenance.caveats.capture_time));
});

test('the scene-level caveats carry the two things an RMSE cannot tell you', () => {
  const measured = { ...NYC_SCENE,
    accuracy_context: { rmse: 3.79, source: 'measured against the supplied reference heights' } };
  const parts = sceneCaveats(DATA, measured);
  assert.deepEqual(parts, [DATA.provenance.caveats.scene_average,
    DATA.provenance.caveats.capture_time]);
  // The point of the second one: a moving or temporary object is unvalidated.
  assert.match(parts[1], /moving or temporary/);
  assert.deepEqual(sceneCaveats(null, measured), []);
});

test('the capture-time caveat stays with the dataset it is about', () => {
  // A DEM-anchored alpine scene: a ceiling, not a measured residual, and
  // nothing to do with anyone's LiDAR flight dates.
  const alpine = {
    is_metric: true, provenance: { source_filename: 'zermatt_s2.tif' },
    accuracy_context: { rmse: 4, source: 'Copernicus GLO-30 vertical accuracy ceiling' },
  };
  const parts = sceneCaveats(DATA, alpine);
  assert.deepEqual(parts, [DATA.provenance.caveats.scene_average]);
  // And a scene with no figure at all gets neither sentence.
  assert.deepEqual(sceneCaveats(DATA, { is_metric: false }), []);
});

test('the panel states the tile count and split, taken from the file', () => {
  const coverage = DATA.provenance.coverage;
  assert.ok(coverage, 'the measured file records no coverage');
  const line = coverageLine(DATA);
  Object.entries(coverage.tiles_by_split).forEach(([split, count]) => {
    assert.ok(line.includes(count.toLocaleString()), `${count} missing from "${line}"`);
    assert.ok(line.includes(split), `${split} missing from "${line}"`);
  });
  assert.ok(provenanceLine(DATA, null).includes(line));
  assert.equal(coverageLine(null), '');
  assert.equal(coverageLine({ provenance: {} }), '');
});

test('class names and cities are read from the file, never assumed', () => {
  assert.equal(classNames(DATA).get(3), DATA.provenance.class_names['3']);
  assert.equal(classNames(null).size, 0);
  assert.equal(cityForScene({ provenance: { source_filename: 'ZZZ_1.png' } }, DATA), null);
  assert.equal(cityForScene({}, DATA), null);
  assert.equal(classError(DATA, 'nowhere', 'building'), null);
  assert.match(provenanceLine(DATA, null), new RegExp(DATA.provenance.cities.join(', ')));
});

test('the module names no city, dataset or sensor of its own', () => {
  const source = fs.readFileSync(path.join(ROOT, 'src/stage3_render/js/uncertainty.js'), 'utf8');
  const code = source.replace(/\/\*\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
  ['GAMUS', 'NYC', 'DC', 'PHL', 'LiDAR', '0.33'].forEach((token) => {
    assert.ok(!code.includes(token), `${token} is hardcoded in uncertainty.js`);
  });
});

/**
 * Every scene.json the project ships or has built locally.
 *
 * @returns {{dir: string, meta: object}[]} Scenes found on disk.
 */
function scenesOnDisk() {
  const roots = [
    path.join(ROOT, 'src/stage3_render/scenes'),
    path.join(ROOT, 'demo_data/scenes'),
  ];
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

test('sweep: every scene on disk shows figures that match the data file', () => {
  const scenes = scenesOnDisk();
  assert.ok(scenes.length >= 4, `only ${scenes.length} scene.json found`);

  scenes.forEach(({ dir, meta }) => {
    const hasMask = Boolean(meta.class_mask_file);
    const display = errorDisplay(meta, DATA, { hasMask, classesPresent: ALL_CLASSES });

    if (!meta.is_metric) {
      assert.equal(display.available, false, `${dir}: unitless scene offered figures`);
      assert.doesNotMatch(display.reason, /\d/, `${dir}: unitless scene printed a number`);
      return;
    }
    if (!hasMask) {
      assert.equal(display.available, false, `${dir}: no mask but figures offered`);
      assert.ok(display.reason.length > 0, `${dir}: no reason given`);
      return;
    }
    assert.equal(display.available, true, `${dir}: metric and masked but unavailable`);
    display.entries.forEach((entry) => {
      const block = DATA.per_city[display.city];
      if (entry.insufficient) {
        assert.ok(!block.per_class[entry.name],
          `${dir}: ${entry.name} is withheld here but measured in the file`);
        return;
      }
      assert.equal(entry.rmse, block.per_class[entry.name].rmse,
        `${dir}: ${entry.name} does not match the file`);
    });
    // Borrowed figures must always be labelled as such.
    assert.equal(display.borrowed, cityForScene(meta, DATA) === null, dir);
    if (display.borrowed) assert.ok(display.borrowedNote, `${dir}: borrowed but unlabelled`);
  });
});

test('the viewer hardcodes no city and no measured figure', () => {
  const source = fs.readFileSync(path.join(ROOT, 'src/stage3_render/js/viewer.js'), 'utf8');
  const code = source.replace(/\/\*\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
  // Only what the viewer could print: a bare decimal in code is as likely to
  // be a hue or an opacity as a measurement -- 0.72 is both the ramp's hue
  // and, by coincidence, one city's bias.
  const literals = (code.match(/'[^'\n]*'|"[^"\n]*"|`[^`]*`/g) || []).join('\n');
  Object.keys(DATA.per_city).forEach((city) => {
    assert.ok(!new RegExp(`\\b${city}\\b`).test(literals),
      `${city} appears in viewer.js text`);
  });
  Object.values(DATA.per_city).forEach((block) => {
    Object.values(block.per_class).forEach((entry) => {
      [entry.rmse, entry.bias].forEach((value) => {
        if (value == null) return;
        assert.ok(!literals.includes(value.toFixed(2)),
          `${value.toFixed(2)} is written into viewer.js text`);
      });
    });
  });
});
