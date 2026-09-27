/**
 * Platform front end: upload, progress, view, validate.
 *
 * Deliberately thin. Every number it shows was computed by the pipeline or the
 * validation harness server-side; nothing is recomputed here, so a figure in
 * the browser cannot drift from what the command line would report.
 */

const el = (id) => document.getElementById(id);
const state = {
  file: null, reference: null, jobId: null, poll: null, aborted: false,
  // Set from the moment an upload is sent until the job reaches a terminal
  // state. Guards against a second submission being started over the top of a
  // running one -- an impatient double-click on "Reconstruct terrain" used to
  // queue the same file twice.
  busy: false,
};

/**
 * Where the in-flight job id is remembered across a page reload.
 *
 * Per-tab (sessionStorage), so it never leaks into a fresh window. Reloading
 * or navigating away mid-run used to orphan the job: it kept running on the
 * server, but the page came back to an empty upload form with no way to reach
 * the scene it was building.
 */
const RESUME_KEY = 'depthwizard.job';

/** Show exactly one of the four top-level panels. @param {string} name Panel. @returns {void} */
function showPanel(name) {
  for (const id of ['upload', 'progress', 'error', 'result']) {
    el(`panel-${id}`).hidden = id !== name;
  }
  // Every way out of the progress panel is a way out of "busy", including the
  // ones that bypass showResult/showError. Clearing it here rather than at
  // each call site is what makes a stuck "Reconstruct terrain" button
  // impossible.
  if (name !== 'progress') state.busy = false;
  // The prepared-scene list belongs with the upload step, and only once it
  // has something in it — `loadGallery` un-hides it when that is true.
  const gallery = el('panel-gallery');
  if (name !== 'upload') gallery.hidden = true;
  else if (gallery.dataset.ready === '1') gallery.hidden = false;
}

/** Forget the in-flight job, so a reload starts clean. @returns {void} */
function forget() {
  try { sessionStorage.removeItem(RESUME_KEY); } catch { /* private mode */ }
}

/** Point out the drop zone after a file was dropped outside it. @returns {void} */
function dropMissedHint() {
  const drop = el('drop');
  drop.classList.add('missed');
  setTimeout(() => drop.classList.remove('missed'), 1200);
}

/** Format bytes for the chosen-file line. @param {number} n Bytes. @returns {string} Text. */
const fmtBytes = (n) => (n > 1048576 ? `${(n / 1048576).toFixed(1)} MB`
  : `${(n / 1024).toFixed(0)} KB`);

/** Wire the drop zone and file inputs. @returns {void} */
function bindUpload() {
  const drop = el('drop');
  const input = el('file');

  const choose = (file) => {
    state.file = file;
    el('chosen').hidden = !file;
    el('chosen').textContent = file ? `✓ ${file.name} · ${fmtBytes(file.size)}` : '';
    el('go').disabled = !file;
  };

  drop.addEventListener('click', () => input.click());
  drop.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
  });
  input.addEventListener('change', () => choose(input.files[0] || null));
  for (const type of ['dragenter', 'dragover']) {
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add('over'); });
  }
  for (const type of ['dragleave', 'drop']) {
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove('over'); });
  }
  drop.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) { input.files = e.dataTransfer.files; choose(file); }
  });

  // A file dropped anywhere but the drop zone would otherwise be opened by the
  // browser, replacing the whole platform with a raw image. In front of an
  // audience that looks exactly like a crash, and the only way back is the
  // back button.
  for (const type of ['dragover', 'drop']) {
    window.addEventListener(type, (e) => {
      if (drop.contains(e.target)) return;
      e.preventDefault();
      if (type === 'drop') dropMissedHint();
    });
  }

  el('reference').addEventListener('change', (e) => {
    state.reference = e.target.files[0] || null;
    el('reference-chosen').hidden = !state.reference;
    el('reference-chosen').textContent = state.reference
      ? `✓ ${state.reference.name} — metric output and accuracy comparison enabled`
      : '';
  });

  el('go').addEventListener('click', submit);
  el('retry').addEventListener('click', () => { forget(); showPanel('upload'); });
  el('another').addEventListener('click', () => { forget(); showPanel('upload'); });
  el('cancel').addEventListener('click', cancel);
}

/** Upload the chosen files and start polling. @returns {Promise<void>} Resolves when queued. */
async function submit() {
  if (!state.file || state.busy) return;
  state.busy = true;
  const form = new FormData();
  form.append('image', state.file);
  if (state.reference) form.append('reference', state.reference);
  for (const key of ['model_size', 'max_tile_size', 'anchor_count', 'anchor_strategy']) {
    form.append(key, el(key).value);
  }
  // Left blank on georeferenced imagery, which states its own.
  const gsd = el('pixel_size_m').value.trim();
  if (gsd) form.append('pixel_size_m', gsd);

  el('go').disabled = true;
  el('progress-file').textContent = state.file.name;
  setProgress(0.01, 'Uploading…', null);
  showPanel('progress');
  state.aborted = false;

  try {
    const response = await fetch('/api/upload', { method: 'POST', body: form });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) { showError(body); return; }
    state.jobId = body.id;
    try { sessionStorage.setItem(RESUME_KEY, body.id); } catch { /* private mode */ }
    poll();
  } catch (err) {
    showError({ error: 'Could not reach the server.',
      remedy: 'Check that it is still running, then try again.',
      detail: String(err) });
  } finally {
    el('go').disabled = false;
  }
}

/** Ask the server to abandon the running job. @returns {Promise<void>} Resolves when sent. */
async function cancel() {
  forget();
  if (!state.jobId) { showPanel('upload'); return; }
  state.aborted = true;
  clearTimeout(state.poll);
  try { await fetch(`/api/jobs/${state.jobId}/cancel`, { method: 'POST' }); } catch { /* best effort */ }
  showPanel('upload');
}

/**
 * Update the progress bar and step list.
 *
 * @param {number} fraction Progress in [0,1].
 * @param {string} label Current status line.
 * @param {string|null} step Current step key.
 * @returns {void}
 */
function setProgress(fraction, label, step) {
  el('bar-fill').style.width = `${Math.max(2, fraction * 100).toFixed(1)}%`;
  // The bar advances in steps, and the longest of them (a multi-tile Stage 1)
  // can hold one value for several seconds. The stripe animation is the honest
  // way to say "still working" in the gaps: it carries no information about how
  // far along the run is, and the width — which does — never moves on its own.
  el('bar-fill').classList.add('working');
  el('progress-step').textContent = label;
  const order = ['inspecting', 'stage1_depth', 'stage2_calibration',
    'scene_export', 'validation'];
  const current = order.indexOf(step);
  for (const li of el('steps').children) {
    const index = order.indexOf(li.dataset.step);
    li.classList.toggle('active', index === current);
    li.classList.toggle('done', current >= 0 && index < current);
  }
}

/** Poll the job until it finishes. @returns {Promise<void>} Resolves at a terminal state. */
async function poll() {
  if (state.aborted || !state.jobId) return;
  try {
    const response = await fetch(`/api/jobs/${state.jobId}`);
    if (!response.ok) { showError(await response.json()); return; }
    const job = await response.json();

    if (job.state === 'queued') {
      const ahead = job.queue_position ?? 0;
      el('queue').hidden = false;
      el('queue').textContent = ahead > 0
        ? `waiting — ${ahead} job${ahead > 1 ? 's' : ''} ahead`
        : 'next in queue';
    } else {
      el('queue').hidden = true;
    }
    setProgress(job.progress, job.message || job.step_label, job.step);

    if (job.state === 'done') { showResult(job); return; }
    if (job.state === 'failed') { showError(job.error || {}); return; }
    if (job.state === 'cancelled') { forget(); showPanel('upload'); return; }
    state.poll = setTimeout(poll, 500);
  } catch (err) {
    showError({ error: 'Lost contact with the server while processing.',
      remedy: 'It may have stopped. Restart it and upload again.',
      detail: String(err) });
  }
}

/** Show a failure with its remedy. @param {object} payload Error body. @returns {void} */
function showError(payload) {
  forget();
  el('error-message').textContent = payload.error || 'Something went wrong.';
  el('error-remedy').textContent = payload.remedy || '';
  const detail = payload.detail || payload.traceback;
  el('error-detail-wrap').hidden = !detail;
  el('error-detail').textContent = detail || '';
  showPanel('error');
}

/** Render the finished job. @param {object} job Status document. @returns {void} */
function showResult(job) {
  const r = job.result;
  el('viewer').src = `${r.scene_url}&t=${Date.now()}`;
  el('open-full').href = r.scene_url;

  const metric = r.scene.units === 'metres';
  const banner = el('units-banner');
  banner.hidden = false;
  banner.className = `banner ${metric ? 'metric' : 'relative'}`;
  const viaSrtm = r.calibration.path === 'srtm';
  banner.innerHTML = metric
    ? (viaSrtm
      ? '<b>Absolute elevation (metres above datum).</b> Scale was fitted against '
        + `${r.calibration.dem_label || 'a coarse'} 30 m elevation. Accuracy is limited `
        + `to about ${r.calibration.accuracy_ceiling_m} m by the DEM itself.`
      : '<b>Absolute heights (metres).</b> Scale was fitted from the ground control '
        + 'points sampled from your reference heights.')
    : '<b>Relative surface — not metres.</b> No reference heights were supplied, so '
      + 'the shape of the terrain is meaningful but its values are unitless. '
      + 'Nothing shown here is a metric measurement.';

  const facts = [
    ['Source', `${r.input.width} × ${r.input.height}`],
    ['Georeferenced', r.input.is_georeferenced ? (r.input.crs || 'yes') : 'no'],
    ['Stage 1', r.input.is_tiled ? `${r.input.tiles} tiles` : 'single pass'],
    ['Units', r.scene.units_label],
    ['Height range', r.scene.statistics.min === null ? '—'
      : `${r.scene.statistics.min.toFixed(2)} … ${r.scene.statistics.max.toFixed(2)}`
        + (metric ? ' m' : ' (relative)')],
    ['No-data', r.scene.invalid_pixels
      ? `${r.scene.invalid_pixels.toLocaleString()} px` : 'none'],
    ['Total time', `${r.timings.total.toFixed(1)} s`],
  ];
  el('facts').innerHTML = facts
    .map(([k, v]) => `<div class="fact">${k} <b>${v}</b></div>`).join('');

  renderDownload(r.download);
  renderCalibration(r.calibration, r.timings);
  renderValidation(r.validation);
  renderPipelineLink(r.scene_id);
  showPanel('result');
}

/**
 * Point the collapsible pipeline panel at the scene just reconstructed.
 *
 * The panel stays closed until someone opens it, and its frame is not given a
 * source until then, so a result that nobody asks the pipeline question about
 * costs nothing: no second fetch, no two full-resolution stage images decoded
 * behind a closed panel.
 *
 * @param {string} sceneId The finished scene's id.
 * @returns {void}
 */
function renderPipelineLink(sceneId) {
  const card = el('pipeline-card');
  const frame = el('pipeline-frame');
  const full = el('pipeline-full');
  if (!card || !frame) return;
  const query = `scene=${encodeURIComponent(sceneId)}`;
  card.open = false;
  frame.style.height = '0';
  frame.dataset.src = `/pipeline?${query}&embed=1`;
  frame.removeAttribute('src');
  if (full) full.href = `/pipeline?${query}`;
}

/**
 * Load the pipeline panel the first time it is opened, and size it to fit.
 *
 * An iframe has no intrinsic height. The embedded page measures itself and
 * posts its height here, which is what keeps the accuracy card from being
 * clipped off the bottom of a fixed-height frame.
 *
 * @returns {void}
 */
function bindPipelinePanel() {
  const card = el('pipeline-card');
  const frame = el('pipeline-frame');
  if (!card || !frame) return;

  card.addEventListener('toggle', () => {
    if (card.open && !frame.src && frame.dataset.src) frame.src = frame.dataset.src;
  });

  window.addEventListener('message', (event) => {
    if (event.origin !== location.origin) return;
    if (event.source !== frame.contentWindow) return;
    if (event.data?.type !== 'pipeline-height') return;
    const height = Number(event.data.height);
    if (Number.isFinite(height) && height > 0) frame.style.height = `${height}px`;
  });
}

/**
 * Offer the reconstructed surface as a file, labelled with what it contains.
 *
 * The units and the georeferencing are decided server-side by the exporter and
 * only restated here. A float32 raster of metres and one of unitless relative
 * depth look identical once downloaded, so the distinction has to survive on
 * the button, in the filename and in the file's own tags — not just in this
 * page's banner.
 *
 * @param {object|undefined} download The result's download description.
 * @returns {void}
 */
function renderDownload(download) {
  const card = el('download-card');
  if (!download || !download.url) { card.hidden = true; return; }
  card.hidden = false;
  const link = el('download-dsm');
  link.href = download.url;
  link.setAttribute('download', download.filename || 'surface.tif');
  const metric = download.units === 'metres';
  link.textContent = metric ? 'Download DSM (GeoTIFF) ↓'
    : 'Download relative surface (TIFF) ↓';
  el('download-format').textContent = download.georeferenced
    ? `${download.units} · ${download.crs}`
    : `${download.units} · no CRS`;
  el('download-note').textContent = download.note;
}

/**
 * Explain which calibration path ran, including when none could.
 *
 * @param {object} calibration Calibration summary.
 * @param {object} timings Per-stage seconds.
 * @returns {void}
 */
function renderCalibration(calibration, timings) {
  const target = el('calibration');

  if (calibration.path === 'srtm') {
    const t = calibration.transform;
    const d = calibration.diagnostics || {};
    target.innerHTML = `
      <p>${calibration.reason}</p>
      <table>
        <tr><th>Path</th><td>Tier C — DEM anchoring (georeferenced branch)</td></tr>
        <tr><th>DEM</th><td class="mono">${calibration.dem_source}</td></tr>
        <tr><th>Anchors</th><td>${calibration.anchors.selected}
          — ${calibration.anchor_policy}</td></tr>
        <tr><th>Fit</th><td class="mono">elevation = ${t.coefficients[0].toFixed(4)} × depth
          ${t.coefficients[1] >= 0 ? '+' : '−'} ${Math.abs(t.coefficients[1]).toFixed(1)}</td></tr>
        <tr><th>Scene extent</th><td>~${Math.round(d.dem_cells_spanned || 0).toLocaleString()}
          DEM cells${d.weakly_determined ? ' — <b>too few to constrain the fit</b>' : ''}</td></tr>
      </table>
      <div class="banner relative" style="margin-top:12px">
        <b>Accuracy ceiling: ${calibration.accuracy_ceiling_m} m.</b>
        ${calibration.ceiling_note}
        Output is <b>absolute elevation above the DEM's datum</b> (a DSM), not
        height above local ground.
      </div>
      ${calibration.fallback_reason ? `<div class="banner relative" style="margin-top:10px">
        <b>The fitted transform was rejected.</b> ${calibration.fallback_reason}</div>` : ''}`;
    return;
  }

  if (calibration.path !== 'gcp') {
    target.innerHTML = `
      <div class="disabled-note">
        <p style="margin-top:0"><b>No absolute calibration was possible.</b></p>
        <p>${calibration.reason}</p>
        <p class="muted">${calibration.srtm_note}</p>
        <p class="muted">To get metric output, upload a reference height raster
        alongside the image.</p>
      </div>`;
    return;
  }
  const t = calibration.transform;
  const scale = t.coefficients[0];
  const offset = t.coefficients[1];
  target.innerHTML = `
    <p>${calibration.reason}</p>
    <table>
      <tr><th>Path</th><td>Tier C — ground control point anchoring</td></tr>
      <tr><th>Control points</th><td>${calibration.anchors.selected}
        (${calibration.anchors.strategy})</td></tr>
      <tr><th>Fit</th><td class="mono">height = ${scale.toFixed(4)} × depth
        ${offset >= 0 ? '+' : '−'} ${Math.abs(offset).toFixed(3)}</td></tr>
      <tr><th>Fit residual</th><td>${t.diagnostics?.anchor_rmse !== undefined
        ? `${t.diagnostics.anchor_rmse.toFixed(3)} m at the control points` : '—'}</td></tr>
      <tr><th>Stage 2 time</th><td>${(timings.stage2 ?? 0).toFixed(2)} s</td></tr>
    </table>
    ${calibration.fallback_reason ? `<div class="banner relative" style="margin-top:12px">
      <b>The fitted transform was rejected.</b> ${calibration.fallback_reason}</div>` : ''}`;
}

/**
 * Thresholds for the advisory notes on the validation panel.
 *
 * `|r| < 0.2` is where correlation stopped carrying useful signal across our
 * own validation split; `truth_std < 0.5 m` is where a scene has so little
 * vertical variation that correlation becomes unstable regardless of the
 * prediction. Both are stated in the notes rather than applied silently.
 */
const LOW_CORRELATION = 0.2;
const FLAT_SCENE_STD = 0.5;

/**
 * Show the harness's accuracy figures, or say plainly that there are none.
 *
 * RMSE and MAE lead because they are what the rubric names and what
 * calibration actually moves. Correlation is shown separately and labelled as
 * a Stage 1 figure: it is invariant under the affine transform Tier C fits, so
 * presenting it as a calibration result would be mislabelling it.
 *
 * @param {object|null} validation Validation payload.
 * @returns {void}
 */
function renderValidation(validation) {
  const target = el('validation');
  if (!validation) {
    target.innerHTML = `
      <div class="disabled-note">
        <p style="margin-top:0"><b>No reference heights supplied, so there is
        nothing to validate against.</b></p>
        <p>Upload a reference height raster with your image to see RMSE, MAE and
        correlation against it. Deliberately blank rather than showing zeros —
        an empty comparison is not a score of zero.</p>
      </div>`;
    return;
  }
  if (!validation.overall) {
    target.innerHTML = `
      <div class="disabled-note">
        <p style="margin-top:0"><b>Reference heights were supplied, but no
        comparison could be computed.</b></p>
        <p>${validation.unavailable_reason || 'No pixels survived masking.'}</p>
      </div>`;
    return;
  }

  const o = validation.overall;
  const removed = validation.masking?.total_pixels_removed || {};
  const fmt = (v, digits = 3) => (v === null || v === undefined ? '—' : v.toFixed(digits));
  const relief = o.truth_std;
  // Taken from Stage 1, not from the calibrated prediction: identical when the
  // fit is non-degenerate, and still defined when the inverted-fit guard has
  // replaced the transform with a constant.
  const r = validation.stage1_correlation ?? o.correlation;

  target.innerHTML = `
    <table>
      <tr><th>Accuracy</th><th class="num">Value</th></tr>
      <tr><td><b>RMSE</b></td><td class="num"><b>${fmt(o.rmse)} m</b></td></tr>
      <tr><td><b>MAE</b></td><td class="num"><b>${fmt(o.mae)} m</b></td></tr>
      <tr><td>Mean bias</td><td class="num">${fmt(o.bias)} m</td></tr>
      <tr><td>Pixels scored</td><td class="num">${o.n_pixels.toLocaleString()}</td></tr>
    </table>

    ${relief === null || relief === undefined ? '' : `
    <div class="context-note">
      <b>Scene relief: ${fmt(relief, 2)} m</b> — the spread of heights in your
      reference data. Predicting one constant height everywhere would score an
      RMSE of about ${fmt(relief, 2)} m on this scene, so that is the figure
      above to beat.
    </div>`}

    <h3 class="subhead">Structural agreement <span class="tag">Stage 1</span></h3>
    <table>
      <tr><td>Correlation with reference</td>
          <td class="num">${fmt(r, 4)}</td></tr>
    </table>
    <p class="muted">
      How closely the shape of the relative depth map tracks the reference.
      This is a property of Stage 1: calibration fits a scale and offset, which
      cannot change a correlation, so this number is unaffected by the control
      points or the fit.
    </p>
    ${validation.prediction_is_constant ? `<p class="muted">
      The calibration fell back to a constant height for this scene, so the
      figure above is measured on the Stage 1 depth map directly.
    </p>` : ''}
    ${correlationNote(r, relief, fmt)}

    <p class="muted" style="margin-top:14px">
      Computed by the same validation harness the command line uses. The
      ${(removed.fitting_points || 0).toLocaleString()} control-point pixels used to fit
      the transform are excluded, so the fit is never scored against the data that
      chose it. Masking removed
      ${(removed.fill_value || 0).toLocaleString()} fill and
      ${(removed.non_finite || 0).toLocaleString()} non-finite pixels.
    </p>
    <p class="muted">${validation.per_class_note}</p>`;
}

/**
 * Advisory note for an unusual correlation or a near-flat scene.
 *
 * Deliberately factual. It states what was measured and leaves the reader to
 * judge it; it does not argue that a low number is acceptable.
 *
 * @param {number|null} r Correlation.
 * @param {number|null} relief Standard deviation of the reference heights.
 * @param {Function} fmt Number formatter.
 * @returns {string} HTML for the note, or an empty string.
 */
function correlationNote(r, relief, fmt) {
  if (relief !== null && relief !== undefined && relief < FLAT_SCENE_STD) {
    return `<div class="banner relative">
      <b>This scene is almost flat — relief of ${fmt(relief, 3)} m.</b>
      Correlation is unstable when there is little height variation to correlate
      against, so the figure above carries little information either way. RMSE is
      correspondingly small for the same reason.
    </div>`;
  }
  if (r === null || r === undefined || Math.abs(r) >= LOW_CORRELATION) return '';
  return `<div class="banner relative">
    <b>Low structural agreement (|r| &lt; ${LOW_CORRELATION}).</b>
    The predicted surface has little linear relationship with the reference here,
    and the scene does have real relief (${fmt(relief, 2)} m), so this is not a
    flat-scene artefact. Across our validation split, agreement falls as tree
    cover rises (r = −0.38 against tree fraction) and rises with built-up area
    (r = +0.49 against building fraction): a single overhead photo carries little
    height information over dense canopy.
  </div>`;
}

/** Fetch server limits for the upload hint. @returns {Promise<void>} Resolves when shown. */
async function loadLimits() {
  try {
    const health = await (await fetch('/api/health')).json();
    el('limits').textContent =
      `Accepted: ${health.accepted_formats.join(', ')} · up to ${health.max_upload_mb} MB`;
  } catch { el('limits').textContent = ''; }
}

/**
 * Build one gallery entry.
 *
 * @param {object} scene Index entry.
 * @returns {HTMLLIElement} The list item.
 */
function galleryItem(scene) {
  const item = document.createElement('li');
  const link = document.createElement('a');
  link.href = `/viewer/?scene=${encodeURIComponent(scene.dir)}`;
  link.target = '_blank';
  link.rel = 'noopener';
  const name = document.createElement('span');
  name.className = 'g-name';
  name.textContent = scene.name || scene.dir;
  const meta = document.createElement('span');
  meta.className = 'g-meta';
  const units = scene.units === 'metres' ? 'metric' : 'relative (unitless)';
  meta.textContent = `${scene.width} × ${scene.height} px · ${units}`;
  link.append(name, meta);
  item.append(link);

  // A second, separate link rather than a change to the first: opening a
  // prepared scene straight in the viewer is step 2 of the demo and stays
  // exactly as it was. This is the deliberate detour for explaining how the
  // surface was arrived at.
  const stages = document.createElement('a');
  stages.className = 'g-stages';
  stages.href = `/pipeline?scene=${encodeURIComponent(scene.dir)}`;
  stages.target = '_blank';
  stages.rel = 'noopener';
  stages.textContent = 'See the pipeline →';
  item.append(stages);
  return item;
}

/**
 * List the scenes already on disk so there is something to open cold.
 *
 * Doubles as the fallback if live processing fails in front of an audience:
 * these load straight from the viewer with no model, no upload and no queue.
 * The card stays hidden when there is nothing to show, rather than rendering
 * an empty box that reads as broken.
 *
 * Scenes generated by uploads are listed separately from the curated ones.
 * They accumulate one per run, and mixed into the same list they quickly bury
 * the prepared set that a demo actually depends on.
 *
 * @returns {Promise<void>} Resolves once the card is shown or left hidden.
 */
async function loadGallery() {
  try {
    const response = await fetch('/viewer/scenes/index.json', { cache: 'no-store' });
    if (!response.ok) return;
    const { scenes } = await response.json();
    if (!Array.isArray(scenes) || !scenes.length) return;

    // A scene with no `curated` flag came from an upload. Older index files
    // predate the flag entirely; treating those as prepared keeps the card
    // looking the way it always did rather than filing everything as session
    // output.
    const flagged = scenes.some((scene) => scene.curated);
    const prepared = flagged ? scenes.filter((s) => s.curated) : scenes;
    const generated = flagged ? scenes.filter((s) => !s.curated) : [];

    const list = el('gallery');
    list.innerHTML = '';
    for (const scene of prepared) list.append(galleryItem(scene));
    el('gallery-prepared').hidden = !prepared.length;

    const session = el('gallery-session');
    const sessionList = el('gallery-uploads');
    sessionList.innerHTML = '';
    for (const scene of generated) sessionList.append(galleryItem(scene));
    session.hidden = !generated.length;
    el('session-count').textContent = generated.length === 1
      ? '1 scene' : `${generated.length} scenes`;

    el('panel-gallery').dataset.ready = '1';
    el('panel-gallery').hidden = false;
  } catch {
    // A missing or unreadable index is not an error worth showing anyone.
  }
}

/**
 * Pick up a job that was running when the page was last open.
 *
 * Closing the tab or hitting reload does not stop the server: the job carries
 * on and its scene is written. Without this the page came back to an empty
 * form, with the work still running and no way to watch it or reach what it
 * produced.
 *
 * Only a job that is still going is picked up. A reload after one has
 * finished gives back the upload form — a reload is how anyone asks for a
 * clean slate, and the finished scene is one click away under "Generated on
 * this server" rather than pinned over the form.
 *
 * @returns {Promise<boolean>} True if a job was picked up and a panel shown.
 */
async function resumeJob() {
  let jobId = null;
  try { jobId = sessionStorage.getItem(RESUME_KEY); } catch { /* private mode */ }
  if (!jobId) return false;
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    if (!response.ok) { forget(); return false; }
    const job = await response.json();
    if (job.state === 'queued' || job.state === 'running') {
      state.jobId = jobId;
      state.busy = true;
      state.aborted = false;
      el('progress-file').textContent = job.filename;
      setProgress(job.progress, job.message || job.step_label, job.step);
      showPanel('progress');
      poll();
      return true;
    }
  } catch { /* the server may be gone; the upload form is the right fallback */ }
  forget();
  return false;
}

bindUpload();
bindPipelinePanel();
loadLimits();
loadGallery();
showPanel('upload');
// After the panel is set, so a resumed job replaces the upload form rather
// than flashing behind it.
resumeJob();
