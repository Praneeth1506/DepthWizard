/**
 * Slope and aspect from the stored height grid.
 *
 * Pure: no Three.js, no DOM.
 *
 * **It reuses the measuring tool's own definition.** `localGradient` in
 * measure.js is central differences over a stencil, and both the overlay and
 * the click readout call it here on the same smoothed grid, so the colour a
 * pixel is painted and the number printed for that pixel cannot disagree.
 *
 * **Slope needs two real units.** A ratio of a vertical distance to a
 * horizontal one is only an angle when both are in metres, so a relative
 * scene gets no slope map and no degrees -- `slopeUnavailableReason` is the
 * same gate the Slope tool already uses.
 *
 * **What this is not.** The heights are estimates whose own typical error is
 * several metres and is not spread evenly over a scene. A slope derived from
 * them inherits that error, divided by whatever baseline it was measured
 * over, and **nothing here has been checked against a surveyed slope**. The
 * viewer says so beside the legend. No accuracy figure for slope is invented
 * in this file or anywhere else.
 */

import { MEASURE_OK, localGradient, slopeUnavailableReason } from './measure.js';

/**
 * Smoothing scale, in metres on the ground.
 *
 * In metres rather than pixels so a 0.33 m/px aerial tile and a 10 m/px
 * satellite scene are smoothed over the same piece of world: a fixed pixel
 * radius would smooth one over a metre and the other over thirty.
 *
 * 3 m is chosen from the data. A depth model's edges ramp over roughly four
 * pixels at 0.33 m/px -- about 1.3 m -- so 3 m is wide enough to stop that
 * ramp breaking into speckle, and narrow enough that a building keeps its
 * outline and a roof stays flat. It is a presentation choice, not a filter
 * with a derivation behind it.
 */
export const SMOOTHING_M = 3.0;

/**
 * Half-width of the gradient stencil, in metres on the ground.
 *
 * Same reasoning: the slope at a point is measured over a fixed piece of
 * ground, not over a fixed number of pixels.
 */
export const GRADIENT_HALF_SPAN_M = 3.0;

/**
 * Slope classes, in degrees, with the upper bound of each.
 *
 * The last class is open-ended. Chosen to match how terrain is usually
 * talked about -- flat, gentle, moderate, steep, cliff -- rather than to
 * split the range evenly.
 */
export const SLOPE_CLASSES = [
  { upTo: 5, label: '0–5°' },
  { upTo: 15, label: '5–15°' },
  { upTo: 30, label: '15–30°' },
  { upTo: 45, label: '30–45°' },
  { upTo: Infinity, label: 'above 45°' },
];

/**
 * Sequential single-hue ramp for the slope classes, light to dark.
 *
 * ColorBrewer "YlOrBr" without its yellow end: one warm hue varying in
 * lightness, so it survives every form of colour blindness and reads against
 * grey tarmac, green canopy and blue water, none of which it collides with.
 * Deliberately a different hue from the expected-error overlay's purple, so
 * a screenshot of one is never mistaken for the other.
 */
export const SLOPE_RAMP = [
  [254, 227, 145],
  [254, 196, 79],
  [254, 153, 41],
  [217, 95, 14],
  [153, 52, 4],
];

/** Alpha applied to classes below the highlight threshold, 0-255. */
export const DIMMED_ALPHA = 40;

/** Alpha applied to classes at or above the threshold, 0-255. */
export const HIGHLIGHT_ALPHA = 255;

/**
 * Smooth a copy of a height grid over a fixed distance on the ground.
 *
 * Separable box blur, run twice, which approximates a Gaussian closely
 * enough for a presentation layer at a fraction of the cost. The source grid
 * is never modified: these heights are what every measurement and every
 * export reads, and a filter applied to them in place would quietly change
 * reported numbers.
 *
 * No-data pixels are skipped rather than treated as zeros, and a window with
 * nothing valid in it stays NaN, so a hole does not pull its neighbours down.
 *
 * @param {Float32Array} heights Source heights, NaN where invalid.
 * @param {object} meta Scene metadata with `width`, `height`, `pixel_size_m`.
 * @param {number} [metres=SMOOTHING_M] Smoothing scale on the ground.
 * @returns {Float32Array} A new, smoothed grid.
 */
export function smoothHeights(heights, meta, metres = SMOOTHING_M) {
  const { width, height } = meta;
  const pixelSize = meta.pixel_size_m;
  const radius = pixelSize > 0 ? Math.round(metres / (2 * pixelSize)) : 0;
  const out = Float32Array.from(heights);
  if (radius < 1) return out;                 // coarser than the smoothing scale

  const pass = (src, dst, horizontal) => {
    const outer = horizontal ? height : width;
    const inner = horizontal ? width : height;
    for (let a = 0; a < outer; a += 1) {
      for (let b = 0; b < inner; b += 1) {
        let sum = 0;
        let n = 0;
        for (let k = -radius; k <= radius; k += 1) {
          const c = b + k;
          if (c < 0 || c >= inner) continue;
          const value = horizontal ? src[a * width + c] : src[c * width + a];
          if (!Number.isFinite(value)) continue;
          sum += value;
          n += 1;
        }
        const index = horizontal ? a * width + b : b * width + a;
        dst[index] = n ? sum / n : NaN;
      }
    }
  };

  const temp = new Float32Array(out.length);
  for (let repeat = 0; repeat < 2; repeat += 1) {
    pass(out, temp, true);
    pass(temp, out, false);
  }
  return out;
}

/**
 * Stencil half-width in pixels for this scene's resolution.
 *
 * @param {object} meta Scene metadata.
 * @returns {number} At least one pixel.
 */
export function stencilFor(meta) {
  const pixelSize = meta.pixel_size_m;
  if (!(pixelSize > 0)) return 1;
  return Math.max(1, Math.round(GRADIENT_HALF_SPAN_M / pixelSize));
}

/**
 * Slope and aspect at one cell of a smoothed grid.
 *
 * This is the single definition the overlay and the readout both use.
 *
 * @param {Float32Array} smoothed Output of {@link smoothHeights}.
 * @param {object} meta Scene metadata.
 * @param {{col: number, row: number}} cell Raster cell.
 * @returns {object} The gradient measurement from measure.js, unchanged.
 */
export function slopeAt(smoothed, meta, cell) {
  return localGradient(cell, smoothed, meta, stencilFor(meta));
}

/**
 * Which slope class an angle falls in.
 *
 * @param {number} degrees Slope angle.
 * @returns {number} Index into {@link SLOPE_CLASSES}.
 */
export function slopeClass(degrees) {
  return SLOPE_CLASSES.findIndex((c) => degrees < c.upTo);
}

/**
 * The ground size of one cell, along each raster axis.
 *
 * `pixel_size_m` is a single number, so everything downstream assumes square
 * cells. A georeferenced scene can disprove that, and a rectangular cell
 * would make `localGradient`'s single span wrong along one axis -- silently,
 * and by the aspect ratio. Reading both scales from the transform is how
 * that case gets caught instead of mispainted.
 *
 * @param {object|null} meta Scene metadata.
 * @returns {{x: number, y: number, square: boolean}} Cell size per axis in
 *   metres, and whether the two agree to a tenth of a percent.
 */
export function cellSizes(meta) {
  const nominal = (meta && meta.pixel_size_m) || 0;
  const t = ((meta && meta.georeferencing) || {}).transform;
  if (Array.isArray(t) && t.length >= 6
      && Number.isFinite(t[0]) && Number.isFinite(t[4])) {
    const x = Math.abs(t[0]);
    const y = Math.abs(t[4]);
    return { x, y, square: Math.abs(x - y) <= 1e-3 * Math.max(x, y) };
  }
  return { x: nominal, y: nominal, square: true };
}

/**
 * Whether this scene can be given a slope map at all.
 *
 * @param {object|null} meta Scene metadata.
 * @returns {{available: boolean, reason: string}} Availability and, when it
 *   is not available, the sentence to show in place of the control.
 */
export function slopeAvailability(meta) {
  if (!meta) {
    return { available: false, reason: 'No scene is loaded.' };
  }
  const why = slopeUnavailableReason(meta);
  if (why === 'relative_heights') {
    return {
      available: false,
      reason: 'This scene is relative depth. An angle is a vertical distance '
        + 'over a horizontal one, and only the horizontal one is in metres '
        + 'here, so there is no slope to show and no degrees to print.',
    };
  }
  if (why === 'no_pixel_size') {
    return {
      available: false,
      reason: 'This scene does not record a ground sample distance, so the '
        + 'horizontal leg of a slope has no length and an angle cannot be '
        + 'computed.',
    };
  }
  const cells = cellSizes(meta);
  if (!cells.square) {
    return {
      available: false,
      reason: `This scene's cells are ${cells.x} by ${cells.y} m, and the `
        + 'slope here is computed over one span for both axes. A rectangular '
        + 'cell would make the angle wrong along one of them, so no slope is '
        + 'shown rather than a wrong one.',
    };
  }
  return { available: true, reason: '' };
}

/**
 * Whether a scene's georeferencing supports a compass bearing.
 *
 * A bearing needs to know where north is. A north-up transform has zero
 * rotation terms; a rotated one does not, and this viewer has no projection
 * library to work it out, so the honest answer there is the same as for an
 * unreferenced scene.
 *
 * @param {object|null} meta Scene metadata.
 * @returns {boolean} True when north is the top of the raster.
 */
export function hasCompassNorth(meta) {
  const geo = (meta && meta.georeferencing) || null;
  if (!geo || !geo.crs) return false;
  const t = geo.transform;
  if (!Array.isArray(t) || t.length < 6) return false;
  // [a, b, c, d, e, f]: b and d are the rotation terms, e is negative when
  // rows run north to south.
  return Math.abs(t[1]) < 1e-9 && Math.abs(t[3]) < 1e-9 && t[4] < 0;
}

/** Compass points, clockwise from north. */
const COMPASS = ['north', 'north-east', 'east', 'south-east',
  'south', 'south-west', 'west', 'north-west'];

/** Image-relative directions, clockwise from the top of the picture. */
const IMAGE_DIRECTIONS = ['image top', 'image top-right', 'image right',
  'image bottom-right', 'image bottom', 'image bottom-left', 'image left',
  'image top-left'];

/**
 * Describe which way a slope faces.
 *
 * Aspect is the direction water would run: the downhill direction. The
 * gradient from measure.js points uphill in raster axes, so this turns it
 * around and then names it -- as a compass direction only where the scene
 * records a north-up CRS, and otherwise relative to the picture, which is
 * the only frame an unreferenced image has.
 *
 * @param {number|null} aspectDegrees `aspectDegrees` from the gradient, in
 *   the raster frame: 0 along +column, 90 along +row.
 * @param {object} meta Scene metadata.
 * @returns {{text: string, compass: boolean, bearing: number|null}} The
 *   wording, whether it is a compass direction, and the bearing when it is.
 */
export function describeAspect(aspectDegrees, meta) {
  if (!Number.isFinite(aspectDegrees)) {
    return { text: 'level, so it faces nowhere', compass: false, bearing: null };
  }
  // Downhill is opposite the uphill gradient.
  const downhill = (aspectDegrees + 180) * (Math.PI / 180);
  const east = Math.cos(downhill);            // +column
  const south = Math.sin(downhill);           // +row
  if (hasCompassNorth(meta)) {
    const bearing = (Math.atan2(east, -south) * 180) / Math.PI;
    const normalised = (bearing + 360) % 360;
    const point = COMPASS[Math.round(normalised / 45) % 8];
    return { text: `${point} (${Math.round(normalised)}°)`, compass: true,
      bearing: normalised };
  }
  // No north to speak of: describe it against the picture instead, and never
  // print a bearing, which would read as a compass direction.
  const fromTop = (Math.atan2(east, -south) * 180) / Math.PI;
  const index = Math.round(((fromTop + 360) % 360) / 45) % 8;
  return { text: `toward ${IMAGE_DIRECTIONS[index]}`, compass: false, bearing: null };
}

/**
 * Compute a slope class per cell for the overlay texture.
 *
 * Returned as class indices rather than colours so the colouring, the
 * threshold and the legend stay the caller's business and this stays pure.
 *
 * @param {Float32Array} smoothed Output of {@link smoothHeights}.
 * @param {object} meta Scene metadata.
 * @param {number} [step=1] Sample every nth cell; cells between are filled
 *   with the sampled value. 1 computes every cell.
 * @returns {{classes: Int8Array, degrees: Float32Array}} Per-cell class index
 *   (-1 where slope could not be computed) and the angle itself.
 */
export function slopeField(smoothed, meta, step = 1) {
  const { width, height } = meta;
  const classes = new Int8Array(width * height).fill(-1);
  const degrees = new Float32Array(width * height).fill(NaN);
  if (!slopeAvailability(meta).available) return { classes, degrees };

  const half = step >> 1;
  for (let row = 0; row < height; row += step) {
    for (let col = 0; col < width; col += step) {
      // Sampled at the middle of the block it fills, not at its corner: the
      // value then describes the ground it is painted over.
      const g = slopeAt(smoothed, meta, {
        col: Math.min(col + half, width - 1), row: Math.min(row + half, height - 1) });
      if (g.status !== MEASURE_OK || !Number.isFinite(g.degrees)) continue;
      const klass = slopeClass(g.degrees);
      // Fill the step block so a subsampled field still covers the raster.
      for (let r = row; r < Math.min(row + step, height); r += 1) {
        for (let c = col; c < Math.min(col + step, width); c += 1) {
          classes[r * width + c] = klass;
          degrees[r * width + c] = g.degrees;
        }
      }
    }
  }
  return { classes, degrees };
}

/**
 * The sentence that must appear beside any slope figure.
 *
 * Kept here, in one place, so the panel and a recorded caption say the same
 * thing. It states a fact about what has not been done; it is not a figure
 * and must never be replaced by one that has not been measured.
 *
 * @returns {string} The caveat.
 */
export function slopeCaveat() {
  return 'Slope comes from estimated heights whose own error is several '
    + 'metres and is not spread evenly over a scene, and it has not been '
    + 'checked against a surveyed slope. Treat it as a reading of the '
    + 'surface this pipeline produced, not as a measurement of the ground.';
}

/**
 * What a scene's own recorded agreement with its reference says about slope.
 *
 * A scene that records how well its heights correlate with the reference
 * they were anchored on has already told us something the generic caveat
 * cannot: a weak correlation means the reconstruction is smoother than the
 * ground, and a smoother surface has gentler slopes. Zermatt is the case
 * that forced this -- it records 0.24 and its slope map reads gentle on
 * terrain that is anything but.
 *
 * No threshold, no verdict: the number is shown and what a low one implies
 * is stated, and the reader decides what counts as low.
 *
 * @param {object|null} meta Scene metadata.
 * @returns {string|null} The sentence, or null when the scene records no
 *   correlation.
 */
export function correlationNote(meta) {
  const recorded = ((meta && meta.accuracy_context) || {}).height_correlation;
  const value = recorded && recorded.value;
  if (!Number.isFinite(value)) return null;
  return 'Recorded agreement between reconstructed and reference heights for '
    + `this scene: ${value} (1.0 would be perfect). Low values mean relief, `
    + 'and therefore slope, is likely understated.';
}

/**
 * Legend rows for the current threshold.
 *
 * @param {number} threshold Highlight slopes at or above this angle.
 * @returns {{label: string, colour: number[], dimmed: boolean}[]} One row per
 *   class, in order.
 */
export function slopeLegend(threshold) {
  return SLOPE_CLASSES.map((klass, i) => ({
    label: klass.label,
    colour: SLOPE_RAMP[i],
    // A class is dimmed when everything in it is below the threshold.
    dimmed: klass.upTo <= threshold,
  }));
}
