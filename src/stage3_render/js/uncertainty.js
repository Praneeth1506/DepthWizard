/**
 * Typical error by land cover: what the viewer may say, and in what words.
 *
 * Pure. No Three.js, no DOM, so every scene on disk can be swept in a unit
 * test. Nothing in this file is a measurement: every number comes from
 * `data/class_error.json`, which `tools/measure_class_error.py` writes by
 * running the validation harness, and every qualifying sentence is read out of
 * that file's `provenance.caveats`. No city, dataset, resolution or product
 * name is written here -- that is the mistake the SRTM/GLO-30 bug was.
 *
 * What the numbers are: **typical error (RMSE)** per land-cover class,
 * measured over whole scenes. They are not a per-pixel confidence and not a
 * confidence interval, they have no coverage probability, and they are never
 * to be printed with a "±".
 */

import { isCeiling } from './accuracy.js';

/**
 * Sequential single-hue ramp, light (least error) to dark (most).
 *
 * ColorBrewer "Purples" 5-class: one hue varying in lightness, so it survives
 * every form of colour blindness and greyscale printing, and it is a hue that
 * aerial imagery -- grey tarmac, green canopy, blue water -- does not contain,
 * so the tint reads as an overlay rather than as part of the photograph.
 */
export const RAMP = [
  [242, 240, 247],
  [203, 201, 226],
  [158, 154, 200],
  [117, 107, 177],
  [84, 39, 143],
];

/**
 * A class the validation could not measure gets no colour at all.
 *
 * Tried as grey first: on a scene whose commonest class was withheld, grey
 * swamped the photograph and read as a measurement of something. Leaving it
 * untinted says the same thing without competing with the classes that do
 * have a figure, and the legend states it in words.
 */
export const NO_TINT = null;

/** What the measure panel says when the mask has no class at a point. */
export const UNKNOWN_CLASS = 'land cover unknown at this point';

/**
 * Interpolate the ramp.
 *
 * @param {number} t Position, 0..1, clamped.
 * @returns {number[]} `[r, g, b]`, 0..255.
 */
export function rampColour(t) {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(x), RAMP.length - 2);
  const f = x - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
}

/**
 * The city a scene's imagery came from, as the validation data names cities.
 *
 * Derived the way the harness derives it -- the part of the tile stem before
 * the first underscore -- and then looked up in the measured cities. A scene
 * whose filename matches nothing simply has no city, which is the honest
 * answer and the one that triggers the borrowed-figures warning.
 *
 * @param {object} meta A scene's metadata.
 * @param {object|null} data The parsed class-error file.
 * @returns {string|null} A city key present in the data, or null.
 */
export function cityForScene(meta, data) {
  const file = ((meta && meta.provenance) || {}).source_filename || '';
  const stem = String(file).replace(/\.[^.]*$/, '');
  const prefix = stem.split('_')[0];
  const cities = (data && data.per_city) || {};
  return prefix && Object.prototype.hasOwnProperty.call(cities, prefix) ? prefix : null;
}

/**
 * Map class id to class name, from the data file's own table.
 *
 * @param {object|null} data The parsed class-error file.
 * @returns {Map<number, string>} Id to name.
 */
export function classNames(data) {
  const table = ((data && data.provenance) || {}).class_names || {};
  return new Map(Object.entries(table).map(([id, name]) => [Number(id), name]));
}

/**
 * Look up one class's measured error.
 *
 * @param {object|null} data The parsed class-error file.
 * @param {string|null} city Which city's figures to read.
 * @param {string} name Class name.
 * @returns {{rmse: number, mae: number, bias: number|null, n: number}
 *           |{insufficient: true, n: number, reason: string}|null} The entry,
 *   an insufficient-coverage marker, or null when the class was never seen.
 */
export function classError(data, city, name) {
  const block = ((data && data.per_city) || {})[city];
  if (!block) return null;
  const measured = (block.per_class || {})[name];
  if (measured) {
    return {
      rmse: measured.rmse,
      mae: measured.mae,
      bias: measured.bias == null ? null : measured.bias,
      n: measured.n_pixels,
    };
  }
  const thin = (block.insufficient_coverage || {})[name];
  if (thin) return { insufficient: true, n: thin.n_pixels, reason: thin.reason };
  return null;
}

/**
 * The caveat sentences the file supplies, by key.
 *
 * @param {object|null} data The parsed class-error file.
 * @param {string[]} keys Which caveats to collect, in order.
 * @returns {string[]} The sentences present, skipping any the file omits.
 */
export function caveats(data, keys) {
  const all = ((data && data.provenance) || {}).caveats || {};
  return keys.map((k) => all[k]).filter((s) => typeof s === 'string' && s.length > 0);
}

/**
 * What a scene-wide error figure cannot tell you.
 *
 * Shown beside the scene's own RMSE rather than beside the per-class figures,
 * because it qualifies that number: an average over a whole scene says
 * nothing about one object, and an object that moved between the reference
 * survey and the photograph was never validated at all.
 *
 * @param {object|null} data The parsed class-error file.
 * @param {object} meta The scene's metadata, which decides which apply.
 * @returns {string[]} The sentences the file supplies, in reading order.
 */
export function sceneCaveats(data, meta) {
  const context = (meta && meta.accuracy_context) || null;
  if (!context || context.rmse == null) return [];
  const keys = ['scene_average'];
  // The capture-time mismatch is a property of the validation dataset, not of
  // error figures in general. It belongs beside a scene whose own imagery and
  // reference heights came from that dataset, and nowhere else: an alpine
  // scene anchored on a coarse DEM has a different problem entirely, and
  // telling its viewer about someone else's LiDAR would be noise dressed as
  // provenance.
  if (cityForScene(meta, data) && !isCeiling(context)) keys.push('capture_time');
  return caveats(data, keys);
}

/**
 * How much validation stands behind the figures, in the file's own numbers.
 *
 * @param {object|null} data The parsed class-error file.
 * @returns {string} e.g. "1,076 tiles of the val split", or '' when the file
 *   does not record its coverage.
 */
export function coverageLine(data) {
  const coverage = ((data && data.provenance) || {}).coverage || {};
  const bySplit = coverage.tiles_by_split || {};
  const names = Object.keys(bySplit);
  if (!names.length) return '';
  const parts = names.sort().map((name) => {
    const count = bySplit[name].toLocaleString();
    return `${count} tile${bySplit[name] === 1 ? '' : 's'} of the ${name} split`;
  });
  return parts.join(' and ');
}

/**
 * One line naming where the figures came from.
 *
 * @param {object|null} data The parsed class-error file.
 * @param {string|null} city The scene's city, when it is one of them.
 * @returns {string} A sentence built only from the file's own provenance.
 */
export function provenanceLine(data, city) {
  const prov = (data && data.provenance) || {};
  const cities = (prov.cities || []).join(', ');
  const ground = prov.ground_truth || {};
  const dataset = ground.dataset ? `${ground.dataset} ` : '';
  const spacing = ground.pixel_size_m ? ` at ${ground.pixel_size_m} m/px` : '';
  const where = cities ? `${dataset}${cities}${spacing}` : `${dataset}validation`.trim();
  const coverage = coverageLine(data);
  const scope = coverage ? `, ${coverage}` : '';
  return city
    ? `Typical error by land cover, from validation on ${where}${scope}. `
      + `This scene is in ${city}; the figures come from other tiles there, not from it.`
    : `Typical error by land cover, from validation on ${where}${scope}.`;
}

/**
 * Everything the viewer needs to show, or the reason it may not.
 *
 * @param {object} meta A scene's metadata.
 * @param {object|null} data The parsed class-error file.
 * @param {object} [options] `{hasMask, classesPresent}` -- whether the scene
 *   carries a land-cover mask, and the class ids actually in it.
 * @returns {object} `{available, reason, city, borrowed, borrowedNote,
 *   provenance, entries, caveats, range}`. `entries` is one row per class present, each carrying
 *   either a measured `rmse` or `insufficient: true`, never both.
 */
export function errorDisplay(meta, data, options = {}) {
  const base = {
    available: false, reason: '', city: null, borrowed: false,
    provenance: '', entries: [], caveats: [], range: null, borrowedNote: null,
  };

  if (!meta || !meta.is_metric) {
    return {
      ...base,
      reason: 'This scene is relative depth, so there is no metric error to '
        + 'show: the heights are unitless and were never scored in metres.',
    };
  }
  if (!options.hasMask) {
    // The scene's own explanation when it has one -- typically the
    // segmentation resolution guard -- rather than a guess made here.
    const landCover = meta.land_cover || {};
    return {
      ...base,
      reason: landCover.reason
        || 'This scene has no land-cover mask, so there is nothing to attribute '
          + 'an error to per class.',
    };
  }
  if (!data || !data.per_city) {
    return {
      ...base,
      reason: 'No measured validation results are available to this viewer, so '
        + 'no error figures can be shown.',
    };
  }

  const city = cityForScene(meta, data);
  const names = classNames(data);
  const cities = Object.keys(data.per_city);
  // With no match, read the first city's table and say plainly that it is
  // borrowed. Showing nothing would be safer still, but a viewer that hides
  // the figures teaches nothing about how big the errors are; saying "these
  // are from elsewhere" is the honest middle.
  const readFrom = city || cities[0] || null;
  const ids = (options.classesPresent || []).filter((id) => id > 0);

  const entries = ids.map((id) => {
    const name = names.get(id) || `class ${id}`;
    const found = classError(data, readFrom, name);
    if (!found) {
      return { id, name, insufficient: true, n: 0,
        reason: 'this class was not seen in the validated tiles' };
    }
    return { id, name, ...found };
  });

  const measured = entries.filter((e) => !e.insufficient).map((e) => e.rmse);
  // Anchored at zero rather than at the smallest class present, so the ramp
  // position means something on its own: a class twice as far along the ramp
  // has twice the typical error. Stretching the lightest class to the ramp's
  // pale end also made three classes within a metre of each other look
  // identical on screen.
  const range = measured.length ? { min: 0, max: Math.max(...measured) } : null;
  entries.forEach((entry) => {
    if (entry.insufficient || !range) {
      entry.colour = NO_TINT;
      return;
    }
    entry.colour = rampColour(range.max > 0 ? entry.rmse / range.max : 0.5);
  });

  return {
    borrowedNote: city ? null : (caveats(data, ['borrowed_region'])[0] || null),
    available: entries.length > 0,
    reason: entries.length ? '' : 'The land-cover mask contains no classes to '
      + 'attribute an error to.',
    city: readFrom,
    borrowed: !city,
    provenance: provenanceLine(data, city),
    entries,
    // Only what qualifies these per-class figures. The two sentences about
    // what a scene-wide average cannot tell you belong beside the scene's own
    // RMSE, which is a different number in a different part of the panel.
    caveats: caveats(data, city
      ? ['not_a_confidence', 'coverage', 'sample']
      : ['borrowed_region', 'resolution', 'not_a_confidence', 'coverage', 'sample']),
    range,
  };
}

/**
 * What to say beside a measurement taken at a point.
 *
 * @param {object} display The structure from {@link errorDisplay}.
 * @param {number|null} classId Class id under the point, or null.
 * @returns {{name: string, lines: string[]}} A heading and the lines to show.
 */
export function measurementContext(display, classId) {
  if (!display || !display.available) {
    return { name: UNKNOWN_CLASS, lines: [] };
  }
  const entry = display.entries.find((e) => e.id === classId);
  if (!entry) return { name: UNKNOWN_CLASS, lines: [] };

  if (entry.insufficient) {
    return {
      name: entry.name,
      lines: [`Typical error for ${entry.name}: not enough validation data.`],
    };
  }
  const lines = [
    `Typical error for ${entry.name}: <b>${entry.rmse.toFixed(2)} m</b> `
    + `(RMSE over ${entry.n.toLocaleString()} validated pixels`
    + `${display.city ? ` in ${display.city}` : ''}).`,
  ];
  if (entry.bias != null) {
    const direction = entry.bias < 0 ? 'reads low' : 'reads high';
    lines.push(`Average signed error for ${entry.name}: `
      + `<b>${entry.bias.toFixed(2)} m</b> — it ${direction} on the validated tiles.`);
  }
  // A figure measured somewhere else may not be quoted at a point without
  // saying so, which is the whole difference between context and a claim.
  if (display.borrowed && display.borrowedNote) lines.push(display.borrowedNote);
  return { name: entry.name, lines };
}
