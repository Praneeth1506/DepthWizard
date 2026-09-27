/**
 * Render one scene as the pipeline that produced it.
 *
 * Thin on purpose, like the platform's own front end: every number and every
 * sentence of substance is decided server-side in `webapp/stage_view.py`, so a
 * figure here cannot drift from the scene metadata the pipeline wrote. This
 * file lays it out and nothing more.
 *
 * Two modes, one implementation:
 *
 * * standalone, opened from a gallery card for a prepared scene;
 * * `?embed=1`, inside the platform's result panel, where the 3-D view is
 *   already on screen above — so the fourth step drops its own viewer rather
 *   than starting a second WebGL context for the same terrain.
 */

const el = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const SCENE = params.get('scene') || '';
const EMBEDDED = params.get('embed') === '1';

/**
 * Escape text for interpolation into HTML.
 *
 * Scene names and captions come from the server, but a scene name is derived
 * from an uploaded filename, which is user input that has travelled through
 * disk. It is escaped here for the same reason the server sanitises it there.
 *
 * @param {unknown} value Any value.
 * @returns {string} HTML-safe text.
 */
function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[c]);
}

/**
 * Build the colour scale bar for one stage image.
 *
 * The gradient stops are the server's sampling of the very lookup table the
 * PNG was drawn through, so the bar and the picture cannot mean different
 * things by the same colour.
 *
 * @param {object} range The step's range payload.
 * @returns {string} HTML for the bar, or '' when there is nothing to draw.
 */
function scalebar(range) {
  if (!range?.stops?.length) return '';
  const fmt = (v) => (Math.abs(v) >= 1000 ? v.toLocaleString(undefined, {
    maximumFractionDigits: 0 }) : v.toFixed(Math.abs(v) >= 10 ? 1 : 2));
  return `
    <div class="scalebar">
      <div class="scalebar-ramp" style="background:linear-gradient(to right,${
        range.stops.map(esc).join(',')})"></div>
      <div class="scalebar-ends">
        <span>${esc(fmt(range.low))}</span>
        <span>${esc(range.units_short || range.units_label)}</span>
        <span>${esc(fmt(range.high))}</span>
      </div>
    </div>`;
}

/**
 * Build the labelled value range printed under one stage image.
 *
 * This is the load-bearing element of the whole view. Steps 2 and 3 are the
 * same picture — calibration fits a scale and an offset, which cannot change
 * the shape of a surface — so without the two ranges side by side the
 * calibration stage looks as though it did nothing.
 *
 * @param {object|null} range The step's range payload.
 * @returns {string} HTML for the range block, or ''.
 */
function rangeBlock(range) {
  if (!range) return '';
  const unitless = /unitless/i.test(range.units_label);
  const span = range.text.replace(`${range.quantity}: `, '')
    .replace(`, ${range.units_label}`, '');
  return `
    <div class="range">
      <p class="range-label">Value range in this image</p>
      <p class="range-value">${esc(range.quantity)}: ${esc(span)}
        <span class="unit${unitless ? ' warn' : ''}">${esc(range.units_label)}</span></p>
      ${scalebar(range)}
    </div>`;
}

/**
 * Build the calibration and accuracy cards that hang off the Stage 2 step.
 *
 * They belong to Stage 2 rather than floating between steps: which route ran
 * and how well it did are properties of the calibration, and a judge reading
 * the height image should not have to scroll to find out which of three very
 * different things produced it.
 *
 * @param {object} view The stage-view payload.
 * @returns {string} HTML for both cards.
 */
function stage2Cards(view) {
  const c = view.calibration;
  const a = view.accuracy;
  return `
    <div class="attached">
      <h3>Which calibration path ran</h3>
      <p class="path-label ${esc(c.path)}">${esc(c.label)}</p>
      <p class="stage-caption">${esc(c.summary)}</p>
      <p class="muted"><b>Output:</b> ${esc(c.output)}</p>
      ${c.caveats.length ? `<ul class="caveats">${
        c.caveats.map((note) => `<li>${note}</li>`).join('')}</ul>` : ''}
    </div>
    <div class="attached">
      <h3>Accuracy</h3>
      <p class="accuracy-headline ${esc(a.kind)}">${esc(a.headline)}</p>
      <p class="stage-caption">${esc(a.detail)}</p>
      <p class="muted">${esc(view.slope_note)}</p>
    </div>`;
}

/**
 * Build one numbered step.
 *
 * @param {object} step The step payload.
 * @param {object} view The whole stage-view payload, for the attached cards.
 * @returns {string} HTML for the step's card.
 */
function stepCard(step, view) {
  const isViewerStep = step.key === 'stage3';
  let figure;
  if (isViewerStep) {
    figure = EMBEDDED
      ? `<div class="stage-missing">The 3-D view for this scene is on screen
           above this panel.</div>`
      : `<div class="viewer-wrap"><iframe title="3D terrain viewer"
           src="/viewer/?scene=${encodeURIComponent(view.scene_id)}"></iframe></div>`;
  } else if (step.image) {
    figure = `<figure class="stage-figure" style="margin:0">
        <img src="${esc(step.image)}" alt="${esc(step.title)}" loading="lazy">
      </figure>`;
  } else {
    figure = `<div class="stage-missing">${esc(step.unavailable
      || 'This step has no image.')}</div>`;
  }

  return `
    <section class="card stage-step${isViewerStep ? ' stage-viewer' : ''}">
      <div class="stage-figure">${figure}</div>
      <div class="stage-body">
        <div class="stage-head">
          <span class="stage-num">${step.number}</span>
          <div>
            <h2 class="stage-title">${esc(step.title)}</h2>
            <p class="stage-sub">${esc(step.stage)}</p>
          </div>
        </div>
        <p class="stage-caption">${step.caption}</p>
        ${rangeBlock(step.range)}
        ${step.key === 'stage2' ? stage2Cards(view) : ''}
        ${isViewerStep && !EMBEDDED ? `<p class="muted">
          <a class="link" href="${esc(view.viewer_url)}" target="_blank"
             rel="noopener">Open it full screen &#8599;</a> for first-person
          navigation — pointer lock needs the window to be frontmost.</p>` : ''}
      </div>
    </section>`;
}

/**
 * Note that a relative scene's two stage images are identical by construction.
 *
 * Without saying so, two identical pictures with two identical ranges read as a
 * rendering bug rather than as the honest report that nothing was calibrated.
 *
 * @param {object} view The stage-view payload.
 * @returns {string} HTML for the banner, or ''.
 */
function identicalNote(view) {
  if (view.is_metric) return '';
  return `<section class="card"><div class="banner relative" style="margin:0">
    <b>Steps 2 and 3 below are the same image with the same numbers, and that is
    the finding, not a fault.</b> No reference heights and no coordinate system
    were available for this scene, so Stage 2 had nothing to calibrate against
    and passed Stage 1's surface through untouched. The terrain you can fly
    through is real; its values are unitless, and no part of this interface will
    call them metres.
  </div></section>`;
}

/** Fetch the scene's stage view and render it. @returns {Promise<void>} Resolves when shown. */
async function load() {
  if (EMBEDDED) document.body.classList.add('embedded');
  if (!SCENE) {
    fail({ error: 'No scene was named.',
      remedy: 'Open this page from a scene in the gallery.' });
    return;
  }
  el('viewer-link').href = `/viewer/?scene=${encodeURIComponent(SCENE)}`;
  try {
    const response = await fetch(
      `/api/scenes/${encodeURIComponent(SCENE)}/stages`, { cache: 'no-store' });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) { fail(body); return; }
    render(body);
  } catch (err) {
    fail({ error: 'Could not reach the server.',
      remedy: 'Check that it is still running, then reload.', detail: String(err) });
  }
}

/**
 * Show the finished view.
 *
 * @param {object} view The stage-view payload.
 * @returns {void}
 */
function render(view) {
  el('scene-name').textContent = `— ${view.name}`;
  el('viewer-link').href = view.viewer_url;
  el('stages').innerHTML = identicalNote(view)
    + view.steps.map((step) => stepCard(step, view)).join('');
  el('loading').hidden = true;
  el('stages').hidden = false;
  reportHeight();
}

/**
 * Tell the embedding page how tall this document is.
 *
 * An iframe has no intrinsic height, and this one's content grows as its two
 * full-resolution stage images decode. Guessing a height either clipped the
 * accuracy card off the bottom or left a slab of empty space under it, so the
 * document measures itself and the platform page resizes the frame to match.
 *
 * @returns {void}
 */
function reportHeight() {
  if (!EMBEDDED) return;
  const send = () => parent.postMessage(
    { type: 'pipeline-height', height: document.body.scrollHeight }, location.origin);
  send();
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(send).observe(document.body);
  }
  // A lazily decoded image changes the height after the observer's first
  // reading, and Safari does not always fire the observer for it.
  for (const image of document.images) image.addEventListener('load', send);
}

/**
 * Show a failure with its remedy.
 *
 * @param {object} payload Error body.
 * @returns {void}
 */
function fail(payload) {
  el('failed-message').textContent = payload.error || 'Something went wrong.';
  el('failed-remedy').textContent = payload.remedy || '';
  el('loading').hidden = true;
  el('failed').hidden = false;
  reportHeight();
}

load();
