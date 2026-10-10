/**
 * The accuracy note must name the source the scene recorded, and no other.
 *
 * The defect these tests exist for: the viewer printed "Scale was fitted
 * against SRTM" for every DEM-anchored scene, including the ones anchored on
 * Copernicus GLO-30. Fixtures cover the shapes of `accuracy_context` the
 * pipeline produces; the sweep at the bottom runs the real scene.json files,
 * so a scene whose provenance changes cannot quietly disagree with the note.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { accuracyNote, isCeiling, scaleSourceLabel } from '../js/accuracy.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

/** Every product name the project has ever anchored against. */
const PRODUCTS = ['SRTM', 'Copernicus GLO-30', 'GLO-30', 'Copernicus'];

test('a GLO-30 ceiling names GLO-30 and never SRTM', () => {
  const note = accuracyNote({
    rmse: 4.0,
    source: 'Copernicus GLO-30 vertical accuracy ceiling (not a measured fit residual)',
  }, true);
  assert.match(note, /Copernicus GLO-30/);
  assert.doesNotMatch(note, /SRTM/);
  assert.match(note, /ceiling, not a measured residual/);
});

test('an SRTM ceiling names SRTM and never GLO-30', () => {
  const note = accuracyNote({
    rmse: 16.0,
    source: 'SRTM vertical accuracy ceiling (not a measured fit residual)',
  }, true);
  assert.match(note, /SRTM/);
  assert.doesNotMatch(note, /GLO-30/);
});

test('a measured residual quotes the source the scene recorded', () => {
  const note = accuracyNote({
    rmse: 1.5230578762061258,
    source: 'measured against the supplied reference heights',
  }, true);
  assert.match(note, /RMSE 1\.52 m/);
  assert.match(note, /measured against the supplied reference heights/);
  assert.match(note, /not a tolerance for any single measurement/);
  PRODUCTS.forEach((p) => assert.ok(!note.includes(p), `invented ${p}`));
});

test('a ceiling with no source recorded says so instead of guessing', () => {
  const note = accuracyNote({ rmse: 4.0, source: 'vertical accuracy ceiling' }, true);
  assert.match(note, /source of this scale is not recorded/);
  PRODUCTS.forEach((p) => assert.ok(!note.includes(p), `guessed ${p}`));
});

test('a figure with no source at all is printed but not attributed', () => {
  const note = accuracyNote({ rmse: 7.05 }, true);
  assert.match(note, /RMSE 7\.05 m/);
  assert.match(note, /not recorded for this scene/);
  // The old code called this "measured against the supplied reference
  // heights", which is exactly the claim it had no basis for.
  assert.doesNotMatch(note, /measured against the supplied reference heights/);
  PRODUCTS.forEach((p) => assert.ok(!note.includes(p), `guessed ${p}`));
});

test('no figure: a metric scene says there is none, a relative one says nothing', () => {
  assert.match(accuracyNote(null, true), /No accuracy estimate for this scene/);
  assert.equal(accuracyNote(null, false), null);
  assert.equal(accuracyNote({ rmse: null, source: 'whatever' }, false), null);
});

test('the source label is read off the recorded string, not matched against a list', () => {
  assert.equal(scaleSourceLabel({ source: 'ASTER GDEM vertical accuracy ceiling' }),
    'ASTER GDEM');
  assert.equal(scaleSourceLabel({ source: '' }), null);
  assert.equal(scaleSourceLabel(null), null);
  assert.equal(isCeiling({ source: 'measured against reference heights' }), false);
});

test('a source carrying markup cannot inject it into the note', () => {
  const note = accuracyNote({ rmse: 2, source: '<img src=x> vertical accuracy ceiling' }, true);
  assert.match(note, /&lt;img src=x&gt;/);
  assert.doesNotMatch(note, /<img/);
});

/**
 * Find every scene.json the project ships or has built locally.
 *
 * @returns {{dir: string, meta: object}[]} Scenes found on disk.
 */
function scenesOnDisk() {
  const roots = [
    path.join(ROOT, 'src/stage3_render/scenes'),
    path.join(ROOT, 'demo_data/scenes'),       // the curated five, when built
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

test('every scene on disk gets a note that names its own recorded source', () => {
  const scenes = scenesOnDisk();
  // Non-vacuity: the in-repo scenes are committed, so finding none means the
  // sweep is looking in the wrong place rather than that all scenes passed.
  assert.ok(scenes.length >= 4, `only ${scenes.length} scene.json found`);

  scenes.forEach(({ dir, meta }) => {
    const context = meta.accuracy_context;
    const note = accuracyNote(context, Boolean(meta.is_metric));
    const label = scaleSourceLabel(context);
    const where = `${dir}: ${note}`;

    if (label) {
      assert.ok(note.includes(label), `${where} -- does not name ${label}`);
    }
    // Whatever the scene says, the note may not name a product the scene did
    // not: that is the exact failure this test exists for.
    PRODUCTS.forEach((product) => {
      if (!(context && String(context.source || '').includes(product))) {
        assert.ok(!note || !note.includes(product), `${where} -- invented ${product}`);
      }
    });
    if (context && context.rmse != null) {
      assert.match(note, /RMSE|Accuracy ceiling/, where);
    }
  });
});

test('the curated DEM-anchored scenes name GLO-30, matching their metadata', () => {
  const scenes = scenesOnDisk().filter(({ meta }) => isCeiling(meta.accuracy_context));
  scenes.forEach(({ dir, meta }) => {
    const note = accuracyNote(meta.accuracy_context, Boolean(meta.is_metric));
    const recorded = meta.accuracy_context.source;
    const named = scaleSourceLabel(meta.accuracy_context);
    assert.ok(recorded.startsWith(named), `${dir}: ${named} is not what ${recorded} says`);
    assert.ok(note.includes(named), `${dir}: note omits ${named}`);
  });
});
