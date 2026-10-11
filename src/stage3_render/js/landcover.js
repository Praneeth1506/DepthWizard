/**
 * What the viewer may say about where a scene's land-cover mask came from.
 *
 * Pure: no Three.js, no DOM, so every scene on disk can be swept in a test.
 *
 * The distinction this protects is measured versus predicted. A mask that
 * came with the data was checked by somebody; a mask this project's own head
 * produced is a prediction with a published IoU, and the walls, the flythrough
 * subject and the expected-error overlay all rest on it. The viewer used to
 * write "measured (GAMUS ground-truth labels)" into the ground-truth branch,
 * which named a dataset the scene never recorded -- the same class of mistake
 * as the hardcoded SRTM that outlived its DEM. The source decides the wording
 * here, and a dataset is named only when the scene names one.
 */

/** Wording for each recorded mask source. No dataset is named in any of them. */
const SOURCES = {
  'ground-truth': { kind: 'measured', suffix: 'labels supplied with this scene' },
  ground_truth: { kind: 'measured', suffix: 'labels supplied with this scene' },
  model: { kind: 'predicted', suffix: "by this project's own model" },
  none: { kind: 'none', suffix: '' },
};

/**
 * Describe a scene's land-cover mask.
 *
 * @param {object|null} landCover A scene's `land_cover` metadata.
 * @returns {{label: string, reason: string, share: string, measured: boolean}
 *           |null} The parts to render, or null when the scene records none.
 */
export function maskNote(landCover) {
  if (!landCover) return null;
  const source = String(landCover.source || '');
  const known = Object.prototype.hasOwnProperty.call(SOURCES, source)
    ? SOURCES[source] : null;
  // A scene that records a dataset gets it named; one that does not, does not.
  // Guessing here is how a predicted mask would come to carry a dataset's
  // name and its authority.
  const dataset = typeof landCover.dataset === 'string' && landCover.dataset
    ? landCover.dataset : null;

  let label;
  if (!known) {
    label = 'Land cover: <b>source not recorded</b>';
  } else if (known.kind === 'none') {
    label = 'Land cover: <b>none</b>';
  } else if (known.kind === 'measured') {
    label = `Land cover: <b>measured</b> (${dataset ? `${dataset} ` : ''}`
      + `${known.suffix})`;
  } else {
    label = `Land cover: <b>predicted</b> ${known.suffix}`
      + (dataset ? ` (trained on ${dataset})` : '');
  }

  const share = landCover.class_share
    ? ` Building ${(100 * (landCover.class_share.building || 0)).toFixed(1)}%, `
      + `tree ${(100 * (landCover.class_share.tree || 0)).toFixed(1)}%.`
    : '';
  return {
    label,
    reason: landCover.reason || '',
    share,
    measured: Boolean(known && known.kind === 'measured'),
  };
}
