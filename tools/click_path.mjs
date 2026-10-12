// Click-path check: the ten rehearsed demo steps against a running server. Run: PLAYWRIGHT=<path to playwright/index.mjs> BASE=http://127.0.0.1:8000 node tools/click_path.mjs
/** Click-path regression: the ten rehearsed steps, asserted, printed live. */
const { chromium } = await import(process.env.PLAYWRIGHT || 'playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:8000';
const b = await chromium.launch({ headless: false, args: ['--use-angle=metal'] });
const ctx = await b.newContext({ viewport: { width: 1280, height: 800 }, acceptDownloads: true });
const p = await ctx.newPage();
const errs = [];
p.on('pageerror', e => errs.push(`pageerror: ${e.message}`));
p.on('console', m => { if (m.type() === 'error' && !/404|favicon/.test(m.text())) errs.push(m.text()); });
let pass = 0; let fail = 0;
const check = (n, ok, d = '') => {
  if (ok) { pass += 1; console.log(`PASS ${n} ${d}`); } else { fail += 1; console.log(`FAIL ${n} ${d}`); }
};
const ready = () => p.waitForFunction(() => document.getElementById('loading').hidden, null, { timeout: 120000 });

// 1 - landing page lists the five curated scenes.
await p.goto(`${BASE}/`, { waitUntil: 'load' });
const cards = await p.locator('a:has-text("See the pipeline")').count();
check('1-landing-page', cards >= 5, `pipeline links=${cards}`);

// 2 - scene 01 loads.
await p.goto(`${BASE}/viewer/?scene=01-new-york-best&res=512`, { waitUntil: 'load' });
await ready();
check('2-scene-01-loads', (await p.textContent('#units')).includes('m'),
  `units=${(await p.textContent('#units')).trim()}`);

// 3 - orbit drag moves the camera.
const c0 = await p.evaluate(() => [...window.__viewer.camera.position.toArray()]);
await p.mouse.move(700, 400); await p.mouse.down();
await p.mouse.move(820, 440, { steps: 8 }); await p.mouse.up();
await p.waitForTimeout(300);
const c1 = await p.evaluate(() => [...window.__viewer.camera.position.toArray()]);
check('3-orbit-drag', Math.hypot(c1[0]-c0[0], c1[1]-c0[1], c1[2]-c0[2]) > 1);

// 4 - the rehearsed height measurement, from the recorded raster cells.
await p.click('#tool-height');
const h = await p.evaluate(() => {
  const s = window.__viewer;
  const { heights, meta } = s.data;
  const at = (col, row) => heights[row * meta.width + col];
  return at(531, 36) - at(700, 980);
});
check('4-height-measurement', Math.abs(h - 12.06) < 0.02, `apron->roof = ${h.toFixed(2)} m`);
check('4-accuracy-note', (await p.textContent('#accuracy-note')).includes('1.52'),
  'RMSE 1.52 m stated beside the tool');
await p.click('#tool-off');

// 5 - first-person mode switch (pointer lock itself cannot be tested here).
await p.keyboard.press('KeyF');
await p.waitForTimeout(300);
check('5-first-person-mode', (await p.evaluate(() => window.__viewer.mode)) === 'fly');
await p.keyboard.press('KeyF');
await p.waitForTimeout(1200);   // let orbit damping settle before the snapshot

// 6 - flythrough: plays, and Esc restores.
const before = await p.evaluate(() => [...window.__viewer.camera.position.toArray()]);
await p.click('#fly-play');
await p.waitForTimeout(1000);
const playing = await p.evaluate(() => !!window.__viewer.flight);
await p.keyboard.press('Escape');
await p.waitForTimeout(300);
const back = await p.evaluate(() => [...window.__viewer.camera.position.toArray()]);
const stoppedOk = !(await p.evaluate(() => !!window.__viewer.flight));
const drift = Math.hypot(back[0]-before[0], back[1]-before[1], back[2]-before[2]);
// Tolerance, not equality: orbit damping is still settling when the snapshot
// is taken, so the honest claim is "back where it was", not "bit-identical".
check('6-flythrough-plays-and-cancels', playing && stoppedOk && drift < 0.05,
  `started=${playing} stopped=${stoppedOk} drift=${drift.toExponential(1)}`);

// 7/8 - live upload path.
await p.goto(`${BASE}/`, { waitUntil: 'load' });
await p.setInputFiles('input[type=file]', new URL('../sample_data/PHL_0496.png', import.meta.url).pathname);
await p.click('button:has-text("Reconstruct terrain")');
await p.waitForFunction(() => /relative \(unitless\)|relative surface/i.test(document.body.innerText),
  null, { timeout: 180000 });
const body = await p.innerText('#panel-result');
check('7-upload-reconstructs', /relative/i.test(body), 'result panel reports a relative surface');
// The only RMSE on this page is the invitation to supply reference heights,
// not a figure claimed for this upload.
// Scoped to the result panel: other scenes' names in the gallery carry their
// own measured RMSE, which says nothing about this upload.
const rmseMentions = [...body.matchAll(/RMSE/g)]
  .map((m) => body.slice(Math.max(0, m.index - 90), m.index));
const prompts = rmseMentions.filter((t) => /Upload a reference height raster/i.test(t));
check('8-no-invented-metres', prompts.length === rmseMentions.length,
  `RMSE in result panel=${rmseMentions.length}, of which "supply reference heights" prompts=${prompts.length}`);

// 8b - the reason DEM anchoring did not run names no product it did not use.
const demNote = (body.match(/[^.]*anchoring needs georeferencing[^.]*\./) || [''])[0].trim();
check('8b-dem-note-product-neutral', /DEM anchoring needs georeferencing/.test(demNote)
  && !/SRTM|GLO-30|Copernicus/.test(demNote), `"${demNote}"`);

// 9 - the DSM download.
const dl = p.waitForEvent('download', { timeout: 60000 });
await p.click('a:has-text("Download"), button:has-text("Download")');
const file = (await dl).suggestedFilename();
check('9-dsm-download', /relative|unitless/i.test(file), `file=${file}`);

// 10 - picker switches scenes inside the viewer.
await p.goto(`${BASE}/viewer/?scene=02-zermatt-alps&res=512`, { waitUntil: 'load' });
await ready();
// The note shows only while a tool is armed -- that is deliberate.
await p.click('#tool-height');
const zermatt = (await p.textContent('#accuracy-note')).replace(/\s+/g, ' ');
await p.click('#tool-off');
check('10a-zermatt-ceiling', /ceiling, not a measured residual/i.test(zermatt)
  && /4\.00 m/.test(zermatt), zermatt.slice(0, 70) + '…');
await p.selectOption('#scene', '05-washington-relative');
await ready();
const dcUnits = (await p.textContent('#units')).trim();
check('10b-dc-unitless', /relative/i.test(dcUnits) && !(await p.isHidden('#relative-note')),
  `units=${dcUnits}`);

console.log(errs.length ? `ERRORS: ${errs.join(' | ')}` : 'no console errors');
console.log(`click path: ${pass} passed, ${fail} failed`);
await b.close();
