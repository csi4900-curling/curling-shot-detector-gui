// End-to-end test of the GUI in a real browser (Playwright, Chromium), through the gateway
// to a running backend: pages, facade, gateway, API and engine together.
//
//   NODE_PATH=<dir with node_modules/playwright> node tests/e2e.cjs BASE_URL FLOW [ARGS]
//
// BASE_URL is the frontend, e.g. http://localhost:8000
// FLOW
//   run VIDEO                  open VIDEO's saved calibration, press "Save & run" (nothing changes in
//                              the calibration) and wait for the gamesheets; open the first in the player
//   unchanged [VIDEO..]        open each video's calibration and press Save: the file must not change
//   redraw VIDEO [--run]       delete every sheet and draw it again with mouse clicks and drags at the
//                              coordinates of VIDEO's saved calibration; --run then presses "Save & run"
//                              and waits for the gamesheets (then the player)
//   houses VIDEO               remove VIDEO's houses (first camera segment) and click them again at the saved
//                              coordinates, save and compare; then the player's house diagram (needs
//                              shots/VIDEO_positions.json with a settled shot)
//   upload FILE COPY_FROM      drop FILE on the home page, answer "Static camera", copy COPY_FROM's
//                              calibration in the editor, run, wait for the gamesheets (then the player)
// Prints one JSON line per check; exits 1 if any check failed.
const { chromium } = require("playwright");
const fs = require("fs");

const [base, flow, ...args] = process.argv.slice(2);
const results = [];
let failed = false;
function check(name, ok, detail) {
  results.push({ name, ok, ...detail });
  if (!ok) failed = true;
  console.log(JSON.stringify({ check: name, ok, ...detail }));
}

async function openCalib(page, vid) {
  await page.goto(`${base}/calibrate.html?v=${encodeURIComponent(vid)}`);
  await page.waitForFunction(() => document.querySelector("#sheets").children.length > 0);
  await page.waitForFunction(() => !document.querySelector("#loading").classList.contains("on"), null, { timeout: 60000 });
}
async function toScreen(page, x, y) {
  return page.evaluate(([x, y]) => {
    const svg = document.getElementById("svg"), pt = svg.createSVGPoint();
    pt.x = x; pt.y = y;
    const q = pt.matrixTransform(svg.getScreenCTM());
    return [q.x, q.y];
  }, [x, y]);
}
async function editorGates(page) {
  return page.evaluate(() => gates.map(g => ({ id: g.id, sheet: g.sheet, hog: g.hog, toward: g.toward,
    stone_px: g.stone_px, squash: g.squash, back_px: g.back_px, fwd_px: g.fwd_px })));
}
async function msgText(page) { return (await page.textContent("#msg")).trim(); }

async function unchanged(page, vids) {
  for (const v of vids) {
    await openCalib(page, v);
    await page.click("#save");
    await page.waitForFunction(() => /^(Saved|No changes)|error|fail/i.test(document.querySelector("#msg").textContent.trim()));
    const m = await msgText(page);
    check(`unchanged:${v}`, m.startsWith("No changes"), { msg: m });
  }
}

async function drawGate(page, g) {
  await page.click("#add");
  for (const p of g.hog) {
    const [x, y] = await toScreen(page, p[0], p[1]);
    await page.mouse.click(x, y);
  }
  const i = await page.evaluate(() => gates.length - 1);
  // drag the arrow tip from where the editor put it to the calibrated direction point
  const tip = await page.evaluate((i) => gates[i].toward, i);
  const [sx, sy] = await toScreen(page, tip[0], tip[1]);
  const [tx, ty] = await toScreen(page, g.toward[0], g.toward[1]);
  await page.mouse.move(sx, sy);
  await page.mouse.down();
  await page.mouse.move((sx + tx) / 2, (sy + ty) / 2, { steps: 4 });
  await page.mouse.move(tx, ty, { steps: 4 });
  await page.mouse.up();
  const card = page.locator(`.card[data-i="${i}"]`);
  const label = card.locator('[data-f="sheet"]');
  await label.fill(g.sheet); await label.press("Tab");
  if (g.stone_px) {
    await card.locator('[data-f="auto"]').uncheck();
    const sp = page.locator(`.card[data-i="${i}"] [data-f="stone_px"]`);
    await sp.fill(String(g.stone_px)); await sp.press("Tab");
  }
  const sq = page.locator(`.card[data-i="${i}"] [data-f="squash"]`);
  await sq.fill(String(g.squash)); await sq.press("Tab");
  for (const f of ["back_px", "fwd_px"]) {
    if (g[f] === undefined) continue;
    await page.locator(`.card[data-i="${i}"] details`).evaluate(d => { d.open = true; });
    const inp = page.locator(`.card[data-i="${i}"] [data-f="${f}"]`);
    await inp.fill(String(g[f])); await inp.press("Tab");
  }
}

// after a run the editor opens the gamesheets (sheets.html): one sheet per shot; a click on one opens the player
// at that shot
async function waitShots(page, vid, timeoutMs) {
  await page.waitForURL(u => u.pathname.endsWith("/sheets.html"), { timeout: timeoutMs });
  await page.waitForFunction(() => /^\d+$/.test(document.querySelector("#count").textContent));
  const url = new URL(page.url());
  const count = parseInt(await page.textContent("#count"), 10);
  const drawn = await page.locator("#grid a.gs").count();
  const shown = (await page.textContent("#vidName")).trim();
  check(`sheets:${vid}`, url.searchParams.get("v") === vid && shown === vid && drawn === count, { url: page.url(), count, drawn });
  if (drawn) {
    const first = await page.locator("#grid a.gs .no").first().textContent();
    await page.locator("#grid a.gs").first().click();
    await page.waitForURL(u => u.pathname.endsWith("/player.html"), { timeout: 15000 });
    await page.waitForFunction(() => !!document.querySelector(".row.sel"));
    const sel = (await page.textContent(".row.sel .n")).trim();
    check(`sheet-to-player:${vid}`, sel === first.trim() && new URL(page.url()).searchParams.has("t"), { sheet: first, player: sel });
  }
  return count;
}

async function redraw(page, vid, run) {
  const orig = (await (await page.request.get(`${base}/api/calib?v=${encodeURIComponent(vid)}`)).json()).calib;
  const want = orig.segments[0].gates;
  await openCalib(page, vid);
  page.on("dialog", d => d.accept());
  while (await page.locator(".card").count()) await page.locator('.card [data-a="del"]').first().click();
  for (const g of want) await drawGate(page, g);
  const got = await editorGates(page);
  let maxErr = 0;
  want.forEach((g, i) => {
    const h = got[i];
    for (const [a, b] of [[g.hog[0], h.hog[0]], [g.hog[1], h.hog[1]], [g.toward, h.toward]])
      maxErr = Math.max(maxErr, Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]));
  });
  const same = want.every((g, i) => got[i].sheet === g.sheet && (got[i].stone_px || null) === (g.stone_px || null)
    && got[i].squash === g.squash && got[i].back_px === g.back_px && got[i].fwd_px === g.fwd_px);
  check(`redraw:${vid}`, got.length === want.length && maxErr <= 0.5 && same,
    { sheets: got.length, max_point_error_px: Math.round(maxErr * 100) / 100, fields_equal: same });
  if (!run) {
    await page.click("#save");
    await page.waitForFunction(() => /^(Saved|No changes)/.test(document.querySelector("#msg").textContent.trim()));
    check(`save:${vid}`, true, { msg: await msgText(page) });
    return;
  }
  const t0 = Date.now();
  await page.click("#run");
  const n = await waitShots(page, vid, 15 * 60 * 1000);
  check(`run:${vid}`, n > 0, { detections: n, seconds: Math.round((Date.now() - t0) / 1000) });
}

// remove the first segment's houses and click them again (tee, back, front, left, right) at the saved
// coordinates, save, and compare the file; then the player's house diagram, when positions exist
async function housesFlow(page, vid) {
  const get = async (path) => { const r = await page.request.get(`${base}/api/${path}`); return r.ok() ? r.json() : null; };
  const orig = (await get(`calib?v=${encodeURIComponent(vid)}`)).calib;
  const want = (orig.segments[0].houses || []).filter(h => [h.tee, ...h.pts].every(p => p[0] >= 0 && p[0] <= 640 && p[1] >= 0 && p[1] <= 360));
  if (!want.length) { check(`houses:${vid}`, false, { error: "the calibration has no house inside the picture to redraw" }); return; }
  await openCalib(page, vid);
  page.on("dialog", d => d.accept());
  while (await page.locator('#houses [data-ha="del"]').count()) await page.locator('#houses [data-ha="del"]').first().click();
  for (const h of want) {
    await page.click("#addHouse");
    for (const p of [h.tee, ...h.pts]) { const [x, y] = await toScreen(page, p[0], p[1]); await page.mouse.click(x, y); }
    const i = await page.evaluate(() => houses.length - 1);
    await page.selectOption(`#houses .card[data-h="${i}"] [data-hf="sheet"]`, h.sheet);
    await page.selectOption(`#houses .card[data-h="${i}"] [data-hf="end"]`, h.end);
  }
  const fits = await page.evaluate(() => houses.map(h => { const f = fitHouse(h); return f ? f.err : null; }));
  await page.click("#save");
  await page.waitForFunction(() => /^(Saved|No changes)/.test(document.querySelector("#msg").textContent.trim()));
  const saved = (await get(`calib?v=${encodeURIComponent(vid)}`)).calib.segments[0].houses || [];
  let maxErr = 0, same = saved.length === want.length;
  want.forEach((h, i) => {
    const s = saved[i];
    if (!s || s.sheet !== h.sheet || s.end !== h.end) { same = false; return; }
    [h.tee, ...h.pts].forEach((p, k) => { const q = [s.tee, ...s.pts][k]; maxErr = Math.max(maxErr, Math.abs(p[0] - q[0]), Math.abs(p[1] - q[1])); });
  });
  check(`houses:${vid}`, same && maxErr <= 0.5 && fits.every(e => e !== null && e <= 3),
    { houses: saved.length, max_point_error_px: Math.round(maxErr * 100) / 100, fit_px: fits.map(e => e && Math.round(e * 100) / 100) });
  const pos = await get(`positions?v=${encodeURIComponent(vid)}`);
  if (!pos) return;
  const shown = pos.shots.find(s => s.status === "settled" && s.stones.length);
  if (!shown) return;
  await page.goto(`${base}/player.html?v=${encodeURIComponent(vid)}&t=${shown.t_release}`);
  await page.waitForFunction(() => !document.querySelector("#house").hidden && document.querySelectorAll("#houseSvg .stone").length > 0,
    null, { timeout: 30000 });
  const n = await page.evaluate(() => document.querySelectorAll("#houseSvg .stone").length);
  check(`player-house:${vid}`, n === shown.stones.length, { stones_drawn: n, stones_in_api: shown.stones.length, shot: shown.shot_idx });
}

async function run(page, vid) {
  await openCalib(page, vid);
  const sheets = await page.evaluate(() => gates.length);
  const t0 = Date.now();
  await page.click("#run");
  await page.waitForFunction(() => /Running|unchanged|saved/i.test(document.querySelector("#msg").textContent));
  const msg = await msgText(page);
  const n = await waitShots(page, vid, 15 * 60 * 1000);
  const api = await (await page.request.get(`${base}/api/shots?v=${encodeURIComponent(vid)}`)).json();
  check(`run:${vid}`, n > 0 && n === api.shots.length,
    { sheets, editor_msg: msg, detections_shown: n, detections_in_api: api.shots.length,
      seconds: Math.round((Date.now() - t0) / 1000) });
}

// a video added on the home page first asks how it was filmed
async function answerStatic(page) {
  await page.locator("#choice.cam .camopt").first().waitFor({ timeout: 10000 });
  check("upload:camera-question", (await page.textContent("#dropTitle")).includes("filmed"), {});
  await page.click('#choice.cam [data-cam="static"]');
}

async function upload(page, file, copyFrom) {
  const t0 = Date.now();
  await page.goto(`${base}/`);
  await page.waitForFunction(() => !document.querySelector("#rows").textContent.includes("Loading"));
  await page.setInputFiles("#file", file);
  await answerStatic(page);
  const openSame = page.locator("#openSame");   // shown instead of uploading when the file is already there
  await Promise.race([page.waitForURL(/calibrate\.html/, { timeout: 15 * 60 * 1000 }), openSame.waitFor({ timeout: 15 * 60 * 1000 })]);
  if (await openSame.count()) {   // already uploaded once: take the existing copy
    check("upload:duplicate-prompt", true, { text: (await page.textContent("#dropTitle")).trim() });
    await openSame.click();
    await page.waitForURL(/calibrate\.html/);
  }
  const vid = new URL(page.url()).searchParams.get("v");
  check("upload:calibration-opened", !!vid, { video: vid, seconds: Math.round((Date.now() - t0) / 1000) });
  await page.waitForFunction(() => typeof info !== "undefined" && info !== null);
  const placing = await page.evaluate(() => mode);
  page.on("dialog", d => d.accept());
  await page.selectOption("#copyFrom", copyFrom);
  await page.waitForFunction(() => gates.length > 0);
  check("upload:copied-calibration", true, { video: vid, placing_mode_on_open: placing,
    sheets: await page.evaluate(() => gates.length) });
  await page.click("#run");
  const n = await waitShots(page, vid, 20 * 60 * 1000);
  check("upload:run", n >= 0, { video: vid, detections: n, seconds: Math.round((Date.now() - t0) / 1000) });
  // dropping the same file again offers the existing copy instead of a second upload
  await page.goto(`${base}/`);
  await page.waitForFunction(() => !document.querySelector("#rows").textContent.includes("Loading"));
  await page.setInputFiles("#file", file);
  await answerStatic(page);
  await page.locator("#openSame").waitFor({ timeout: 10000 });
  check("upload:duplicate-detected", (await page.textContent("#dropTitle")).includes(vid),
    { text: (await page.textContent("#dropTitle")).trim() });
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  page.on("console", m => { if (m.type() === "error" && !/Failed to load resource|MEDIA_ERR|video/i.test(m.text())) errors.push(m.text()); });
  try {
    if (flow === "run") await run(page, args[0]);
    else if (flow === "unchanged") await unchanged(page, args.length ? args : ["proxy_01", "proxy_02", "proxy_03", "proxy_04", "proxy_05"]);
    else if (flow === "redraw") await redraw(page, args[0], args.includes("--run"));
    else if (flow === "houses") await housesFlow(page, args[0]);
    else if (flow === "upload") await upload(page, args[0], args[1]);
    else throw new Error(`unknown flow ${flow}`);
  } catch (e) {
    check(`${flow}:exception`, false, { error: String(e).slice(0, 500) });
  }
  check("no-page-errors", errors.length === 0, { errors });
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
