/**
 * The sun the viewer draws must be the sun the project already computed, and
 * the words beside it must never outrun what the scene records.
 *
 * The anchor test is against `astral`: every georeferenced scene on disk
 * carries the azimuth and elevation `src/webapp/sun.py` computed for its
 * coordinates and instant, so this module can be checked against a library
 * rather than against itself.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  MIN_SUN_ELEVATION_DEG, clampToDaylight, daylightLabel, daylightWindow,
  formatSolarTime, sceneSunContext, solarPosition, solarTimeToUTC, sunLabel,
  utcToSolarTime,
} from '../js/sunpath.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

/** The angle the viewer uses where a scene has no sun of its own. */
const FALLBACK = { azimuthDeg: 75, elevationDeg: 22 };

/**
 * Every scene.json on disk.
 *
 * @returns {{dir: string, meta: object}[]} Scenes found.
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

test('it reproduces the positions astral recorded for the real scenes', () => {
  const lit = scenesOnDisk().filter(({ meta }) => (meta.lighting || {}).instant_utc);
  assert.ok(lit.length >= 2, `only ${lit.length} scene(s) carry a recorded sun`);
  lit.forEach(({ dir, meta }) => {
    const l = meta.lighting;
    const got = solarPosition(l.latitude, l.longitude, new Date(l.instant_utc));
    assert.ok(Math.abs(got.azimuthDeg - l.sun_azimuth_deg) < 0.05,
      `${dir}: azimuth ${got.azimuthDeg.toFixed(3)} vs astral ${l.sun_azimuth_deg}`);
    // Looser on elevation: astral applies atmospheric refraction and this does
    // not, which is worth a few hundredths of a degree near 25 degrees up.
    assert.ok(Math.abs(got.elevationDeg - l.sun_elevation_deg) < 0.2,
      `${dir}: elevation ${got.elevationDeg.toFixed(3)} vs astral ${l.sun_elevation_deg}`);
  });
});

test('the sun rises in the east and sets in the west', () => {
  // London in March: unambiguous, and a mirrored azimuth branch fails here.
  const lat = 51.5;
  const lon = -0.13;
  const morning = solarPosition(lat, lon, new Date('2026-03-21T07:00:00Z'));
  const evening = solarPosition(lat, lon, new Date('2026-03-21T17:00:00Z'));
  assert.ok(morning.azimuthDeg > 60 && morning.azimuthDeg < 120,
    `morning azimuth ${morning.azimuthDeg}`);
  assert.ok(evening.azimuthDeg > 240 && evening.azimuthDeg < 300,
    `evening azimuth ${evening.azimuthDeg}`);
  // And it is near due south at local solar noon in the northern hemisphere.
  // Near, not exactly: local solar time here is *mean* solar time, and the
  // equation of time puts the true sun up to a quarter of an hour, about four
  // degrees of azimuth, either side of the meridian depending on the date.
  const noon = solarPosition(lat, lon, solarTimeToUTC('2026-03-21', 720, lon));
  assert.ok(Math.abs(noon.azimuthDeg - 180) < 5, `noon azimuth ${noon.azimuthDeg}`);
});

test('elevation peaks at solar noon and is highest in summer', () => {
  const lat = 45;
  const lon = 0;
  const at = (m, date = '2026-06-21') => solarPosition(
    lat, lon, solarTimeToUTC(date, m, lon)).elevationDeg;
  assert.ok(at(720) > at(600) && at(720) > at(840), 'noon is not the maximum');
  assert.ok(at(720, '2026-06-21') > at(720, '2026-12-21') + 40,
    'summer noon should tower over winter noon at 45N');
  assert.ok(at(0) < 0, 'midnight should be below the horizon');
});

test('local solar time round-trips through UTC', () => {
  const lon = 7.659585;
  const when = solarTimeToUTC('2026-06-21', 411, lon);
  const back = utcToSolarTime(when, lon);
  assert.equal(back.dateISO, '2026-06-21');
  // Millisecond tolerance: the longitude offset is not a whole number of
  // milliseconds, and the return trip reads whole seconds.
  assert.ok(Math.abs(back.minutes - 411) < 1e-3, `round-tripped to ${back.minutes}`);
  // Noon local solar time really is the sun's highest point, which is the
  // whole reason for using it instead of a timezone we do not have.
  const noon = solarPosition(46, lon, solarTimeToUTC('2026-06-21', 720, lon));
  const before = solarPosition(46, lon, solarTimeToUTC('2026-06-21', 660, lon));
  assert.ok(noon.elevationDeg > before.elevationDeg);
});

test('the daylight window excludes the sun below the horizon', () => {
  const lat = 46;
  const lon = 7.66;
  const window = daylightWindow(lat, lon, '2026-06-21');
  assert.equal(window.kind, 'day');
  for (let m = window.startMinutes; m <= window.endMinutes; m += 7) {
    const { elevationDeg } = solarPosition(lat, lon, solarTimeToUTC('2026-06-21', m, lon));
    assert.ok(elevationDeg >= MIN_SUN_ELEVATION_DEG - 0.6,
      `elevation ${elevationDeg.toFixed(2)} inside the window at ${m} min`);
  }
  // Just outside it, the sun is on or under the horizon.
  const before = solarPosition(
    lat, lon, solarTimeToUTC('2026-06-21', window.startMinutes - 10, lon));
  assert.ok(before.elevationDeg < MIN_SUN_ELEVATION_DEG);
  assert.equal(daylightLabel(window), '');
});

test('polar day and polar night are named, not papered over', () => {
  const night = daylightWindow(78.2, 15.6, '2026-12-21');   // Svalbard, midwinter
  assert.equal(night.kind, 'polar-night');
  assert.ok(night.maxElevationDeg < 0);
  assert.match(daylightLabel(night), /does not rise/);
  assert.equal(clampToDaylight(600, night), night.startMinutes);

  const day = daylightWindow(78.2, 15.6, '2026-06-21');     // the same place, midsummer
  assert.equal(day.kind, 'polar-day');
  assert.match(daylightLabel(day), /does not set/);
  assert.equal(clampToDaylight(180, day), 180, 'midnight sun must stay reachable');
});

test('clamping keeps a requested time inside the day', () => {
  const window = { kind: 'day', startMinutes: 300, endMinutes: 1200 };
  assert.equal(clampToDaylight(60, window), 300);
  assert.equal(clampToDaylight(1400, window), 1200);
  assert.equal(clampToDaylight(700, window), 700);
});

test('a scene with coordinates offers a real sun at its recorded instant', () => {
  const meta = JSON.parse(fs.readFileSync(
    path.join(ROOT, 'demo_data/scenes/02-zermatt-alps/scene.json'), 'utf8'));
  const context = sceneSunContext(meta, FALLBACK);
  assert.equal(context.mode, 'solar');
  assert.equal(context.dateISO, '2026-06-21');
  assert.ok(Math.abs(context.azimuthDeg - meta.lighting.sun_azimuth_deg) < 0.05);
  // The default must be the angle the viewer already uses, or opening a scene
  // would look different from how it looks today.
  assert.ok(Math.abs(context.elevationDeg - meta.lighting.sun_elevation_deg) < 0.2);
  assert.equal(context.note, meta.lighting.note);
});

test('a scene without coordinates gets the illustrative branch, and no clock', () => {
  const meta = JSON.parse(fs.readFileSync(
    path.join(ROOT, 'demo_data/scenes/01-new-york-best/scene.json'), 'utf8'));
  const context = sceneSunContext(meta, FALLBACK);
  assert.equal(context.mode, 'illustrative');
  assert.equal(context.dateISO, null);
  assert.equal(context.minutes, null);
  assert.deepEqual(
    { azimuthDeg: context.azimuthDeg, elevationDeg: context.elevationDeg }, FALLBACK);
});

test('a scene with a CRS but no recorded coordinates is still illustrative', () => {
  // Converting projected coordinates needs a projection library the browser
  // does not have; guessing a location would be the invented place the rules
  // forbid.
  const context = sceneSunContext(
    { georeferencing: { crs: 'EPSG:32632' }, lighting: null }, FALLBACK);
  assert.equal(context.mode, 'illustrative');
  assert.equal(context.latitude, null);
});

test('the label shows a time only where there is a place and a date', () => {
  const solar = sunLabel({
    mode: 'solar', dateISO: '2026-06-21', minutes: 411,
    azimuthDeg: 81.331, elevationDeg: 24.93,
  });
  assert.match(solar, /2026-06-21/);
  assert.match(solar, /06:51 local solar time/);
  assert.match(solar, /azimuth 81°, elevation 25°/);

  const illustrative = sunLabel({
    mode: 'illustrative', dateISO: null, minutes: null,
    azimuthDeg: 75, elevationDeg: 22,
  });
  assert.match(illustrative, /Illustrative lighting/);
  assert.match(illustrative, /azimuth 75°, elevation 22°/);
  // No clock, no date, no month name, anywhere.
  assert.doesNotMatch(illustrative, /\d{1,2}:\d{2}/);
  assert.doesNotMatch(illustrative, /\d{4}-\d{2}-\d{2}/);
  assert.doesNotMatch(illustrative, /time of day is|morning|afternoon/i);
});

test('the clock face carries no timezone and wraps correctly', () => {
  assert.equal(formatSolarTime(0), '00:00');
  assert.equal(formatSolarTime(411), '06:51');
  assert.equal(formatSolarTime(1439), '23:59');
  assert.equal(formatSolarTime(1440), '00:00');
  assert.doesNotMatch(formatSolarTime(720), /[A-Za-z]/);
});

test('sweep: every scene on disk gets a sun it is entitled to', () => {
  const scenes = scenesOnDisk();
  assert.ok(scenes.length >= 4, `only ${scenes.length} scene.json found`);
  let solar = 0;
  let illustrative = 0;
  scenes.forEach(({ dir, meta }) => {
    const context = sceneSunContext(meta, FALLBACK);
    const label = sunLabel(context);
    if (context.mode === 'solar') {
      solar += 1;
      assert.ok(Number.isFinite(context.latitude), dir);
      assert.match(label, /local solar time/, dir);
    } else {
      illustrative += 1;
      // The one rule that matters most: no invented time on a scene with no
      // location, in the panel or in a recorded caption.
      assert.doesNotMatch(label, /\d{1,2}:\d{2}/, `${dir}: invented a clock time`);
      assert.doesNotMatch(label, /\d{4}-\d{2}-\d{2}/, `${dir}: invented a date`);
    }
  });
  assert.ok(solar > 0 && illustrative > 0,
    `sweep saw ${solar} solar and ${illustrative} illustrative scenes`);
});
