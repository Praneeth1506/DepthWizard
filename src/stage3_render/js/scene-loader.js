/**
 * Loading a scene payload written by tools/export_for_viewer.py.
 *
 * Separated from the viewer so the fetch/parse path can be reasoned about on
 * its own, and so the viewer never has to guess at units or dimensions.
 */

/**
 * Fetch a scene directory and return its metadata plus decoded heights.
 *
 * @param {string} baseUrl Directory containing scene.json, height.bin, texture.png.
 * @returns {Promise<{meta: object, heights: Float32Array, textureUrl: string}>} Scene data.
 * @throws {Error} If the payload is missing, malformed, or inconsistent.
 */
export async function loadScene(baseUrl) {
  const root = baseUrl.replace(/\/$/, '');
  const metaResponse = await fetch(`${root}/scene.json`);
  if (!metaResponse.ok) {
    throw new Error(`Could not read ${root}/scene.json (HTTP ${metaResponse.status}). `
      + 'Scenes are produced by tools/export_for_viewer.py.');
  }
  const meta = await metaResponse.json();

  const binResponse = await fetch(`${root}/${meta.height_file}`);
  if (!binResponse.ok) {
    throw new Error(`Could not read ${root}/${meta.height_file} (HTTP ${binResponse.status}).`);
  }
  const buffer = await binResponse.arrayBuffer();
  const expected = meta.width * meta.height * 4;
  if (buffer.byteLength !== expected) {
    throw new Error(`${meta.height_file} is ${buffer.byteLength} bytes but `
      + `${meta.width}x${meta.height} float32 needs ${expected}. `
      + 'The payload and its metadata disagree.');
  }
  return {
    meta,
    heights: new Float32Array(buffer),
    textureUrl: `${root}/${meta.texture_file}`,
  };
}

/**
 * Format a height for display, without ever inventing a unit.
 *
 * Relative depth is unitless. Labelling it "m" in the UI would be exactly the
 * misrepresentation the project documentation forbids, so the unit string
 * comes from the scene payload rather than from the viewer.
 *
 * @param {number|null} value Height value.
 * @param {object} meta Scene metadata carrying `is_metric` and `units_label`.
 * @param {number} [digits=2] Decimal places.
 * @returns {string} Formatted value with its unit, or an explicit placeholder.
 */
export function formatHeight(value, meta, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(value)) return '--';
  const unit = meta.is_metric ? ' m' : ' (relative, unitless)';
  return `${value.toFixed(digits)}${unit}`;
}
