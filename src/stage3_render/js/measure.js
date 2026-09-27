/**
 * Measurement maths for the terrain viewer. Pure data, no Three.js, no DOM.
 *
 * Separated so it can be verified against known answers under `node --test`,
 * because these are the most dangerous numbers in the interface: a user who
 * clicks two points and reads "14.2 m" will believe it.
 *
 * Two invariants this module exists to guarantee:
 *
 * 1. **Measurements come from the source heightmap, never from mesh geometry.**
 *    The rendered mesh has vertical exaggeration applied and is downsampled to
 *    the display resolution. Measuring the drawn surface would report the
 *    exaggerated value and silently change when the slider moves.
 * 2. **A measurement that cannot be trusted is refused, not approximated.**
 *    No-data pixels, unitless scenes and unknown pixel size each disable the
 *    part of the result they invalidate, rather than producing a number.
 */

/** Result kinds a measurement can return. */
export const MEASURE_OK = 'ok';
export const MEASURE_NO_DATA = 'no_data';
export const MEASURE_OUT_OF_BOUNDS = 'out_of_bounds';

/**
 * Convert a world-space point on the mesh to source raster indices.
 *
 * The mesh is centred on the origin and spans the full raster, so this is the
 * exact inverse of the placement in `buildTerrainGeometry`. Note it maps back
 * to the FULL-resolution raster regardless of the mesh resolution in use: a
 * measurement must not get coarser because the display mesh was decimated.
 *
 * @param {number} x World X.
 * @param {number} z World Z.
 * @param {object} scene Scene metadata with `width` and `height`.
 * @param {number} gridWidth Mesh vertices per row.
 * @param {number} gridHeight Mesh vertices per column.
 * @param {number} [spacing=1] World units between mesh samples.
 * @returns {{col: number, row: number, inside: boolean}} Raster indices.
 */
export function worldToPixel(x, z, scene, gridWidth, gridHeight, spacing = 1) {
  const halfX = ((gridWidth - 1) * spacing) / 2;
  const halfZ = ((gridHeight - 1) * spacing) / 2;
  // Fraction across the mesh, then across the raster.
  const u = (x + halfX) / ((gridWidth - 1) * spacing);
  const v = (z + halfZ) / ((gridHeight - 1) * spacing);
  const col = Math.round(u * (scene.width - 1));
  const row = Math.round(v * (scene.height - 1));
  const inside = col >= 0 && col < scene.width && row >= 0 && row < scene.height;
  return { col, row, inside };
}

/**
 * Read a true height from the source raster.
 *
 * @param {Float32Array} heights Source heights, row-major, full resolution.
 * @param {object} scene Scene metadata with `width` and `height`.
 * @param {number} col Column index.
 * @param {number} row Row index.
 * @returns {{status: string, height: number|null}} Height or the reason there is none.
 */
export function sampleHeight(heights, scene, col, row) {
  if (col < 0 || row < 0 || col >= scene.width || row >= scene.height) {
    return { status: MEASURE_OUT_OF_BOUNDS, height: null };
  }
  const value = heights[row * scene.width + col];
  if (!Number.isFinite(value)) return { status: MEASURE_NO_DATA, height: null };
  return { status: MEASURE_OK, height: value };
}

/**
 * Measure the vertical difference between two points.
 *
 * This is what "structural height" means for a building: the roof relative to
 * the ground beside it, not the raw raster value.
 *
 * @param {object} a First point `{col, row}`, treated as the base.
 * @param {object} b Second point `{col, row}`, treated as the top.
 * @param {Float32Array} heights Source heights.
 * @param {object} scene Scene metadata.
 * @returns {object} Measurement with `status`, `rise`, and both endpoint heights.
 */
export function measureHeight(a, b, heights, scene) {
  const first = sampleHeight(heights, scene, a.col, a.row);
  const second = sampleHeight(heights, scene, b.col, b.row);
  if (first.status !== MEASURE_OK || second.status !== MEASURE_OK) {
    return {
      status: first.status !== MEASURE_OK ? first.status : second.status,
      rise: null, base: first.height, top: second.height,
    };
  }
  return {
    status: MEASURE_OK,
    base: first.height,
    top: second.height,
    rise: second.height - first.height,
  };
}

/**
 * Whether a slope angle is meaningful for this scene.
 *
 * An angle is a vertical distance over a horizontal one, so BOTH legs must be
 * in the same real unit. A ground sample distance alone is not enough: a
 * relative scene has a real horizontal metre but an arbitrary vertical unit,
 * and `atan(unitless / metres)` is a number with no meaning that would still
 * print as degrees. That combination is not hypothetical — a georeferenced
 * image whose calibration falls back to relative has exactly it.
 *
 * @param {object} scene Scene metadata.
 * @returns {string|null} Null when slope is available, otherwise the reason.
 */
export function slopeUnavailableReason(scene) {
  const pixelSize = scene.pixel_size_m;
  if (!(typeof pixelSize === 'number' && pixelSize > 0)) return 'no_pixel_size';
  if (!scene.is_metric) return 'relative_heights';
  return null;
}

/**
 * Measure slope between two points.
 *
 * **Requires a known ground sample distance.** Slope is a ratio of a vertical
 * distance to a horizontal one; with pixel size unknown the horizontal leg has
 * no length and an angle cannot be computed. Rather than invent a pixel size,
 * this returns `pixelSizeKnown: false` and leaves the angle null, so the UI can
 * say what is missing.
 *
 * @param {object} a First point `{col, row}`.
 * @param {object} b Second point `{col, row}`.
 * @param {Float32Array} heights Source heights.
 * @param {object} scene Scene metadata; `pixel_size_m` may be null.
 * @returns {object} Slope measurement.
 */
export function measureSlope(a, b, heights, scene) {
  const vertical = measureHeight(a, b, heights, scene);
  const pixelSpan = Math.hypot(b.col - a.col, b.row - a.row);
  const pixelSize = scene.pixel_size_m;
  const unavailable = slopeUnavailableReason(scene);
  const pixelSizeKnown = unavailable === null;

  if (vertical.status !== MEASURE_OK) {
    return { ...vertical, pixelSpan, pixelSizeKnown, run: null, degrees: null, percent: null };
  }
  if (pixelSpan === 0) {
    return { ...vertical, pixelSpan, pixelSizeKnown, run: 0, degrees: null, percent: null,
      status: 'zero_run' };
  }
  if (!pixelSizeKnown) {
    return { ...vertical, pixelSpan, pixelSizeKnown: false, unavailable, run: null,
      degrees: null, percent: null };
  }
  const run = pixelSpan * pixelSize;
  return {
    ...vertical, pixelSpan, pixelSizeKnown: true, unavailable: null, run,
    degrees: (Math.atan2(vertical.rise, run) * 180) / Math.PI,
    percent: (vertical.rise / run) * 100,
  };
}

/**
 * Estimate the local surface gradient around a point.
 *
 * Uses central differences over a window rather than adjacent pixels: on a
 * 1024x1024 raster a one-pixel difference is dominated by noise, and a slope
 * figure that swings wildly with a one-pixel cursor move is worse than none.
 *
 * @param {object} point Centre `{col, row}`.
 * @param {Float32Array} heights Source heights.
 * @param {object} scene Scene metadata; `pixel_size_m` may be null.
 * @param {number} [window=4] Half-width of the difference stencil, in pixels.
 * @returns {object} Gradient measurement.
 */
export function localGradient(point, heights, scene, window = 4) {
  const pixelSize = scene.pixel_size_m;
  const unavailable = slopeUnavailableReason(scene);
  const pixelSizeKnown = unavailable === null;
  const at = (c, r) => sampleHeight(heights, scene, c, r);

  const left = at(point.col - window, point.row);
  const right = at(point.col + window, point.row);
  const up = at(point.col, point.row - window);
  const down = at(point.col, point.row + window);
  if ([left, right, up, down].some((s) => s.status !== MEASURE_OK)) {
    const bad = [left, right, up, down].find((s) => s.status !== MEASURE_OK);
    return { status: bad.status, degrees: null, percent: null, pixelSizeKnown,
      unavailable };
  }
  if (!pixelSizeKnown) {
    return { status: MEASURE_OK, degrees: null, percent: null,
      pixelSizeKnown: false, unavailable };
  }
  const span = 2 * window * pixelSize;
  const dzdx = (right.height - left.height) / span;
  const dzdy = (down.height - up.height) / span;
  const magnitude = Math.hypot(dzdx, dzdy);
  return {
    status: MEASURE_OK,
    pixelSizeKnown: true,
    unavailable: null,
    degrees: (Math.atan(magnitude) * 180) / Math.PI,
    percent: magnitude * 100,
    aspectDegrees: (Math.atan2(dzdy, dzdx) * 180) / Math.PI,
  };
}

/**
 * Format a height value with its unit, refusing to imply metres.
 *
 * A bare number next to a 3D building reads as metres whatever the caption
 * says, so a unitless scene gets an explicit suffix on the value itself.
 *
 * @param {number|null} value Height or difference.
 * @param {object} scene Scene metadata carrying `is_metric`.
 * @param {number} [digits=2] Decimal places.
 * @returns {string} Formatted value.
 */
export function formatMeasurement(value, scene, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '--';
  return scene.is_metric
    ? `${value.toFixed(digits)} m`
    : `${value.toFixed(digits)} rel`;
}
