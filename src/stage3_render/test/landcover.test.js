/**
 * A predicted mask may never be described as measured, and a dataset may
 * never be named for a scene that did not record one.
 *
 * The defect: the viewer wrote "measured (GAMUS ground-truth labels)" for the
 * ground-truth branch, naming a dataset no scene records and leaving the
 * wording to a lookup table rather than to the scene.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { maskNote } from '../js/landcover.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

/** Dataset names that must never appear unless the scene names them. */
const DATASETS = ['GAMUS', 'LoveDA', 'DFC2019', 'LiDAR'];

test('a model-predicted mask is predicted, and names no dataset', () => {
  const note = maskNote({ source: 'model', class_share: { building: 0.09, tree: 0 } });
  assert.match(note.label, /<b>predicted<\/b>/);
  assert.doesNotMatch(note.label, /measured/);
  assert.equal(note.measured, false);
  DATASETS.forEach((d) => assert.ok(!note.label.includes(d), `named ${d}`));
  assert.match(note.share, /Building 9\.0%/);
});

test('supplied labels are measured, and still name no dataset of their own', () => {
  const note = maskNote({ source: 'ground-truth' });
  assert.match(note.label, /<b>measured<\/b>/);
  assert.equal(note.measured, true);
  DATASETS.forEach((d) => assert.ok(!note.label.includes(d), `named ${d}`));
});

test('both spellings of the ground-truth source are accepted', () => {
  assert.equal(maskNote({ source: 'ground_truth' }).measured, true);
  assert.equal(maskNote({ source: 'ground-truth' }).measured, true);
});

test('a dataset is named only when the scene records one', () => {
  const measured = maskNote({ source: 'ground-truth', dataset: 'GAMUS' });
  assert.match(measured.label, /measured.*GAMUS/);
  // On a prediction the same field says what it was trained on, never what it
  // measured -- the two must not read alike.
  const predicted = maskNote({ source: 'model', dataset: 'GAMUS' });
  assert.match(predicted.label, /predicted/);
  assert.match(predicted.label, /trained on GAMUS/);
  assert.doesNotMatch(predicted.label, /measured/);
});

test('an unrecorded or unknown source says so instead of claiming measurement', () => {
  ['', 'something-else', undefined].forEach((source) => {
    const note = maskNote({ source });
    assert.match(note.label, /source not recorded/);
    assert.equal(note.measured, false);
  });
  assert.equal(maskNote(null), null);
});

test('no mask at all is "none", with the scene\'s own reason beside it', () => {
  const note = maskNote({ source: 'none', reason: 'Segmentation disabled — 10 m/px.' });
  assert.match(note.label, /<b>none<\/b>/);
  assert.equal(note.measured, false);
  assert.match(note.reason, /Segmentation disabled/);
  assert.equal(note.share, '');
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

test('sweep: no scene on disk gets a note that overstates its mask', () => {
  const scenes = scenesOnDisk();
  assert.ok(scenes.length >= 4, `only ${scenes.length} scene.json found`);
  let predicted = 0;
  let measured = 0;

  scenes.forEach(({ dir, meta }) => {
    const note = maskNote(meta.land_cover);
    if (!note) {
      assert.ok(!meta.class_mask_file || !meta.land_cover,
        `${dir}: has a mask but no land_cover record`);
      return;
    }
    const source = (meta.land_cover || {}).source;
    if (source === 'model') {
      predicted += 1;
      assert.doesNotMatch(note.label, /measured/, `${dir}: a prediction called measured`);
    }
    if (source === 'ground-truth' || source === 'ground_truth') {
      measured += 1;
      assert.match(note.label, /measured/, dir);
    }
    DATASETS.forEach((name) => {
      if (!(meta.land_cover || {}).dataset) {
        assert.ok(!note.label.includes(name), `${dir}: label names ${name} unprompted`);
      }
    });
  });
  // Non-vacuity: the sweep must actually see both kinds, or it proves nothing.
  assert.ok(predicted > 0, 'no model-predicted scene was swept');
  assert.ok(measured > 0, 'no ground-truth scene was swept');
});

test('the viewer writes no mask wording of its own', () => {
  const source = fs.readFileSync(path.join(ROOT, 'src/stage3_render/js/viewer.js'), 'utf8');
  const code = source.replace(/\/\*\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
  const literals = (code.match(/'[^'\n]*'|"[^"\n]*"|`[^`]*`/g) || []).join('\n');
  assert.ok(!/Land cover:/.test(literals), 'the mask label is back in viewer.js');
  DATASETS.forEach((name) => {
    assert.ok(!literals.includes(name), `${name} is hardcoded in viewer.js text`);
  });
});
