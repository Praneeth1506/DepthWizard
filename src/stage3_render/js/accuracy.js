/**
 * The accuracy note shown beside a measurement, derived from scene metadata.
 *
 * Kept out of viewer.js and free of Three.js and the DOM so it can be tested
 * against every scene.json on disk without a browser.
 *
 * **Nothing here names a data source.** The viewer used to say "Scale was
 * fitted against SRTM" for every DEM-anchored scene, which stayed in the copy
 * when the default source became Copernicus GLO-30 -- wrong product, right
 * number, printed next to a height a judge is invited to trust, and from
 * 2026-10-10 burned into recorded flythrough video as well. The source name
 * now comes from the scene's own `accuracy_context.source` and from nowhere
 * else; when the scene does not record one, the note says so rather than
 * picking the likely answer.
 */

/**
 * Escape text that is about to be interpolated into HTML.
 *
 * @param {string} text Raw text.
 * @returns {string} The same text, safe between tags.
 */
function escapeHtml(text) {
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

/**
 * The name of the source a ceiling figure came from.
 *
 * The pipeline writes `"<label> vertical accuracy ceiling (not a measured fit
 * residual)"`, so the label is what precedes "vertical accuracy". This is the
 * same derivation `webapp.stage_view._accuracy_card` uses, deliberately: the
 * pipeline view and the viewer must not be able to name different DEMs for
 * one scene.
 *
 * @param {object|null} context A scene's `accuracy_context`.
 * @returns {string|null} The source's name, or null when none is recorded.
 */
export function scaleSourceLabel(context) {
  const source = (context && context.source) || '';
  const label = String(source).replace(/\s*vertical accuracy.*$/i, '').trim();
  // A source that is only ceiling wording -- "vertical accuracy ceiling", with
  // nothing in front of it -- names no product, and a note must not present
  // the wording as though it were one.
  if (!label || /ceiling/i.test(label)) return null;
  return label;
}

/**
 * Whether a recorded figure is a reference source's ceiling rather than a
 * measured residual.
 *
 * @param {object|null} context A scene's `accuracy_context`.
 * @returns {boolean} True for a ceiling.
 */
export function isCeiling(context) {
  return /ceiling/i.test((context && context.source) || '');
}

/**
 * Build the accuracy note for a scene.
 *
 * Five outcomes, because they are five different claims:
 *
 * 1. a ceiling with a recorded source -- name it;
 * 2. a ceiling with no recorded source -- say the source is not recorded;
 * 3. a measured residual -- quote the recorded source verbatim;
 * 4. a figure whose provenance is missing -- print the figure, attribute
 *    nothing, and say that it cannot be attributed;
 * 5. no figure at all -- say there is none, for a metric scene, and nothing
 *    for a relative one, where metres were never on offer.
 *
 * @param {object|null} context A scene's `accuracy_context`.
 * @param {boolean} isMetric Whether the scene carries metric heights.
 * @returns {string|null} HTML for the note, or null when there is none.
 */
export function accuracyNote(context, isMetric) {
  const rmse = context && context.rmse != null ? Number(context.rmse) : null;
  if (rmse === null || !Number.isFinite(rmse)) {
    if (!isMetric) return null;
    return 'No accuracy estimate for this scene — no reference heights were '
      + 'supplied, so individual measurements carry unknown error.';
  }

  const notATolerance = '<b>It is not a tolerance for any single '
    + 'measurement</b> — individual points may be considerably better or worse '
    + 'than the scene average.';
  const label = scaleSourceLabel(context);

  if (isCeiling(context)) {
    const attribution = label
      ? `Scale was fitted against <b>${escapeHtml(label)}</b>, whose own `
        + 'vertical accuracy is about that, so nothing here is better however '
        + 'small the fit residual looks.'
      : '<b>The source of this scale is not recorded for this scene</b>, so '
        + 'the reference behind the ceiling cannot be named here.';
    return `Accuracy ceiling: <b>${rmse.toFixed(2)} m</b>. ${attribution} `
      + '<b>This is a ceiling, not a measured residual</b>, and no reference '
      + 'heights were supplied to check it against.';
  }

  if (!label) {
    // A figure with no provenance is still worth printing -- it is what the
    // scene records -- but it may not be described as measured against
    // anything, which is what this branch used to do by default.
    return `Whole-scene error: <b>RMSE ${rmse.toFixed(2)} m</b>. <b>What it `
      + 'was measured against is not recorded for this scene</b>, so the '
      + `figure cannot be attributed. ${notATolerance}`;
  }

  // Scene-level and point-level error are different quantities. A building in
  // a well-correlated area may be far better than this figure and one under
  // canopy far worse, so the wording must not read as a per-point tolerance.
  return `Whole-scene error: <b>RMSE ${rmse.toFixed(2)} m</b> — `
    + `${escapeHtml(label)}, averaged over every pixel. ${notATolerance}`;
}
