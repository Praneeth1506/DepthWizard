// Baseline-hash check: SHA-256 of each scene's opening frame, overlays off. Run: PLAYWRIGHT=<path to playwright/index.mjs> BASE=http://127.0.0.1:8000 node tools/baseline_hashes.mjs 01-new-york-best 02-zermatt-alps 03-madrid 04-new-york-validated 05-washington-relative
/** Hash the opening frame of each scene, with the sun control untouched. */
const { chromium } = await import(process.env.PLAYWRIGHT || 'playwright');
const BASE = process.env.BASE || 'http://127.0.0.1:8000';
import crypto from 'node:crypto';
const b = await chromium.launch({ headless: false, args: ['--use-angle=metal'] });
const p = await (await b.newContext({ viewport: { width: 1280, height: 860 } })).newPage();
for (const scene of process.argv.slice(2)) {
  await p.goto(`${BASE}/viewer/?scene=${scene}&res=512`, { waitUntil: 'load' });
  await p.waitForFunction(() => document.getElementById('loading').hidden, null, { timeout: 120000 });
  await p.waitForTimeout(1200);
  const png = await p.evaluate(() => {
    const s = window.__viewer;
    s.renderer.render(s.scene, s.camera);
    return s.renderer.domElement.toDataURL('image/png');
  });
  console.log(`${scene} ${crypto.createHash('sha256').update(png).digest('hex').slice(0, 16)}`);
}
await b.close();
