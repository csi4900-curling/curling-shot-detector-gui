// End-to-end test of the GUI in a real browser (Playwright, Chromium), through the gateway
// to a running backend: pages, facade, gateway, API and engine together.
//
//   NODE_PATH=<dir with node_modules/playwright> node tests/e2e.cjs BASE_URL FLOW [ARGS]
//
// BASE_URL is the frontend, e.g. http://localhost:8000
// FLOW
//   run VIDEO                  open VIDEO's saved calibration, press "Save & run" (nothing changes in
//                              the calibration) and wait for the shot player
//   unchanged [VIDEO..]        open each video's calibration and press Save: the file must not change
//   redraw VIDEO [--run]       delete every sheet and draw it again with mouse clicks and drags at the
//                              coordinates of VIDEO's saved calibration; --run then presses "Save & run"
//                              and waits for the shot player
//   houses VIDEO               remove VIDEO's houses (first camera segment) and click them again at the saved
//                              coordinates, save and compare; then the player's house diagram (needs
//                              shots/VIDEO_positions.json with a settled shot)
//   upload FILE COPY_FROM      drop FILE on the home page, copy COPY_FROM's calibration in the editor,
//                              run, wait for the shot player
//   label VIDEO [OUT.csv]      on the labelling page of VIDEO (which has detections): the control rows; confirm suggestions and
//                              shots of your own, undo, reload, export the CSV (also written to OUT.csv),
//                              clear the list and load the CSV back
//   label-upload FILE [OUT.csv]  open the home page for labelling (?mode=label), drop FILE (a video Chromium plays, e.g.
//                              WebM; it must have no detections), confirm shots with the keyboard while it
//                              plays, export the CSV
//   label-local FILE [OUT.csv]  with no backend running: the home page opens the labelling
//                              page on a file from this computer (FILE, e.g. WebM), nothing is uploaded or
//                              suggested; step buttons and keys, confirm a shot, export the CSV, reload and
//                              open FILE again; the play button; Sheets 1 and Directions B leave one button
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

async function waitPlayer(page, vid, timeoutMs) {
  await page.waitForURL(u => u.pathname.endsWith("/player.html"), { timeout: timeoutMs });
  await page.waitForFunction(() => /^\d+$/.test(document.querySelector("#listCount").textContent));
  const url = new URL(page.url());
  const count = parseInt(await page.textContent("#listCount"), 10);
  const shown = (await page.textContent("#vidName")).trim();
  check(`player:${vid}`, url.searchParams.get("v") === vid && shown === vid, { url: page.url(), count });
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
  const n = await waitPlayer(page, vid, 15 * 60 * 1000);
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
  const n = await waitPlayer(page, vid, 15 * 60 * 1000);
  const api = await (await page.request.get(`${base}/api/shots?v=${encodeURIComponent(vid)}`)).json();
  check(`run:${vid}`, n > 0 && n === api.shots.length,
    { sheets, editor_msg: msg, detections_in_player: n, detections_in_api: api.shots.length,
      seconds: Math.round((Date.now() - t0) / 1000) });
}

async function upload(page, file, copyFrom) {
  const t0 = Date.now();
  await page.goto(`${base}/`);
  await page.waitForFunction(() => !document.querySelector("#rows").textContent.includes("Loading"));
  await page.setInputFiles("#file", file);
  const choice = page.locator("#choice.on");
  await Promise.race([page.waitForURL(/calibrate\.html/, { timeout: 15 * 60 * 1000 }), choice.waitFor({ timeout: 15 * 60 * 1000 })]);
  if (await choice.count()) {   // already uploaded once: take the existing copy
    check("upload:duplicate-prompt", true, { text: (await page.textContent("#dropTitle")).trim() });
    await page.click("#choice a.primary");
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
  const n = await waitPlayer(page, vid, 20 * 60 * 1000);
  check("upload:run", n >= 0, { video: vid, detections: n, seconds: Math.round((Date.now() - t0) / 1000) });
  // dropping the same file again offers the existing copy instead of a second upload
  await page.goto(`${base}/`);
  await page.waitForFunction(() => !document.querySelector("#rows").textContent.includes("Loading"));
  await page.setInputFiles("#file", file);
  await page.locator("#choice.on").waitFor({ timeout: 10000 });
  check("upload:duplicate-detected", (await page.textContent("#dropTitle")).includes(vid),
    { text: (await page.textContent("#dropTitle")).trim() });
}

// labelling page
const CSV_HEAD = "video,shot_idx,time_s,time,sheet,direction,sheet_name,confirmed_by,detected_shot_idx,detected_t_cross,note";
async function exportCSV(page, out) {
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click("#btnExport")]);
  const path = await dl.path(), text = fs.readFileSync(path, "utf8");
  if (out) fs.writeFileSync(out, text);
  return { name: dl.suggestedFilename(), path, text, lines: text.replace(/\r\n$/, "").split("\r\n") };
}
const seekTo = (page, t) => page.evaluate((t) => new Promise((ok) => {   // resolves once the frame is there
  if (vid.readyState < 1) { seek(t, false); ok(); return; }
  vid.addEventListener("seeked", ok, { once: true }); seek(t, false);
}), t);

async function label(page, id, out) {
  const api = await (await page.request.get(`${base}/api/shots?v=${encodeURIComponent(id)}`)).json();
  await page.goto(`${base}/label.html?v=${encodeURIComponent(id)}`);
  await page.waitForFunction(() => sugg && document.querySelectorAll("#sugList .row").length === sugg.length);
  const sug = await page.evaluate(() => sugg.map(s => ({ shot_idx: s.shot_idx, t: s.t, sheet: s.sheet, from: s.from, name: s.name })));
  const names = await page.evaluate(() => sheetNames);
  const buttons = await page.$$eval("#confirms [data-b]", bs => bs.map(b => [b.dataset.b, b.textContent, getComputedStyle(b).backgroundColor]));
  // under the video: the row that moves in it (around play/pause), then one row of confirm buttons (end A's, then
  // end B's), and below the timeline which buttons to show
  const rows = await page.evaluate(() => [".transport", "#confirms", ".which"].map(s => {
    const r = document.querySelector(s).getBoundingClientRect(); return [Math.round(r.top), Math.round(r.bottom)]; }));
  const tops = await page.$$eval("#confirms [data-b]", bs => bs.map(b => Math.round(b.getBoundingClientRect().top)));
  const nav = await page.$$eval("#steps button", bs => bs.map(b => b.dataset.step || b.id));
  check("label:buttons", buttons.length === 4 && buttons.map(b => b[0]).join("") === "0213" && new Set(buttons.map(b => b[2])).size === 4 &&
    new Set(tops).size === 1 && rows[0][1] <= rows[1][0] && rows[1][1] <= rows[2][0] &&
    nav.join(" ") === "-5 -1 -0.5 btnPlay 0.5 1 5" && sug.every(s => s.name === names[+s.sheet - 1]),
    { buttons, sheets: names, rows, nav });
  check("label:suggestions", sug.length === api.shots.length && sug.length > 8,
    { video: id, suggestions: sug.length, detections_in_api: api.shots.length });
  const r2 = (x) => Math.round(x * 100) / 100;
  // a suggestion with no other within 10 s, and a moment with none within 30 s
  const alone = sug.findIndex((s, i) => i >= 5 && sug[i + 1] && s.t - sug[i - 1].t > 10 && sug[i + 1].t - s.t > 10);
  const gap = sug.findIndex((s, i) => i > 0 && s.t - sug[i - 1].t > 60);
  const far = Math.round((sug[gap].t + sug[gap - 1].t) / 2 * 10) / 10;
  const key = (sheet, from) => String(["1A", "1B", "2A", "2B"].indexOf(sheet + from) + 1);
  await page.click('#sugList [data-acc="1"]');                // accepted at the detected time
  await page.click('#sugList [data-acc="3"]');
  await seekTo(page, sug[alone].t + 1.5);                      // its key near a suggestion: paired with it
  await page.keyboard.press(key(sug[alone].sheet, sug[alone].from));
  await seekTo(page, far);                                     // a button far from any: a shot detection missed
  await page.click('#confirms [data-b="3"]');                  // sheet 2, from B
  await page.keyboard.press("4");                              // same moment and sheet again: refused
  const dup = (await page.textContent("#flash")).trim();
  const farRow = await page.evaluate((t) => labels.findIndex(l => l.t === t), far);
  // the page has no note field any more; a note (as from an imported CSV) must still survive the round trip, quoted
  await page.evaluate((i) => { labels[i].note = 'missed, "far" shot'; save(); }, farRow);
  await page.click('#labList [data-del="0"]');
  const afterDel = await page.evaluate(() => labels.length);
  await page.keyboard.press("Control+z");
  const want = [
    { t: r2(sug[1].t), by: "suggestion", det: sug[1].shot_idx, note: "" },
    { t: r2(sug[3].t), by: "suggestion", det: sug[3].shot_idx, note: "" },
    { t: r2(sug[alone].t + 1.5), by: "playhead", det: sug[alone].shot_idx, note: "" },
    { t: far, by: "playhead", det: null, note: 'missed, "far" shot', sheet: "2", from: "B" },
  ].sort((a, b) => a.t - b.t);
  const got = await page.evaluate(() => { matchAll(); return labels.map((l, i) => ({ t: l.t, by: l.by,
    det: match.lab.has(i) ? sugg[match.lab.get(i)].shot_idx : null, note: l.note, ...(match.lab.has(i) ? {} : { sheet: l.sheet, from: l.from }) })); });
  check("label:confirmed", JSON.stringify(got) === JSON.stringify(want) && /already confirmed/.test(dup) && afterDel === 3,
    { labels: got, repeat_key: dup, after_remove: afterDel });
  const counts = await page.evaluate(() => document.querySelector("#sugCount").textContent);
  check("label:suggestions-confirmed", counts === `3 of ${sug.length} confirmed`, { count: counts });
  await page.reload();                                         // kept in this browser
  await page.waitForFunction(() => sugg && document.querySelectorAll("#labList .row").length === 4);
  check("label:restored", (await page.evaluate(() => JSON.stringify(labels.map(l => l.t)))) === JSON.stringify(want.map(w => w.t)), {});
  const csv = await exportCSV(page, out);
  const expect = want.map((w, i) => {
    const s = sug.find(x => x.shot_idx === w.det);
    const note = w.note ? `"${w.note.replace(/"/g, '""')}"` : "";
    return [id, i, w.t.toFixed(2), null, s ? s.sheet : w.sheet, s ? s.from : w.from, s ? s.name : names[1] || "", w.by,
      s ? s.shot_idx : "", s ? s.t : "", note];
  });
  const lineOk = (line, e) => { const c = line.split(","); return e.every((x, k) => x === null || String(x) === (k === 10 ? c.slice(10).join(",") : c[k])); };
  check("label:export", csv.name === `${id}_labels.csv` && csv.lines[0] === CSV_HEAD && csv.lines.length === 5 &&
    expect.every((e, i) => lineOk(csv.lines[i + 1], e)), { file: csv.name, csv: csv.lines });
  page.on("dialog", d => d.accept());
  await page.click("#btnClear");
  const cleared = await page.evaluate(() => labels.length);
  await page.setInputFiles("#csvFile", csv.path);
  await page.waitForFunction(() => labels.length === 4);
  const again = await exportCSV(page);
  check("label:import", cleared === 0 && again.text === csv.text, { cleared_to: cleared });
  await page.click("#btnClear");
}

async function labelUpload(page, file, out) {
  const t0 = Date.now();
  await page.goto(`${base}/?mode=label`);
  await page.waitForFunction(() => !document.querySelector("#rows").textContent.includes("Loading"));
  const note = await page.isVisible("#modeNote");
  const rows = await page.locator("#rows .vcard").count(), btns = await page.locator('#rows .vact[href^="label.html"]').count();
  check("label-upload:home-mode", note && rows > 0 && btns === rows,
    { drop_title: (await page.textContent("#dropTitle")).trim(), videos: rows, label_buttons: btns });
  await page.setInputFiles("#file", file);
  const choice = page.locator("#choice.on"), failed = page.locator("#msg.on");
  await Promise.race([page.waitForURL(/label\.html/, { timeout: 15 * 60 * 1000 }), choice.waitFor({ timeout: 15 * 60 * 1000 }),
    failed.waitFor({ timeout: 15 * 60 * 1000 })]);
  if (!/label\.html/.test(page.url()) && await failed.count()) throw new Error((await failed.textContent()).trim());
  if (await choice.count()) { await page.click("#choice a.primary"); await page.waitForURL(/label\.html/); }
  const id = new URL(page.url()).searchParams.get("v");
  await page.waitForFunction(() => /No detection has been run/.test(document.querySelector("#sugNote").textContent));
  check("label-upload:no-suggestions", (await page.locator("#sugList .row").count()) === 0 && await page.evaluate(() => sugg === null),
    { video: id, seconds: Math.round((Date.now() - t0) / 1000), note: (await page.textContent("#sugNote")).trim().slice(0, 80) });
  await page.click('[data-pop="playPop"]');                    // Source is under Playback
  await page.selectOption("#selSrc", "source");                // the proxy is H.264, which Playwright's Chromium lacks
  await page.keyboard.press("Escape");                         // closes Playback
  await page.waitForFunction(() => vid.readyState >= 2, null, { timeout: 60000 });
  check("label-upload:video-plays", true, { source: await page.inputValue("#selSrc"), duration_s: await page.evaluate(() => vid.duration) });
  await page.evaluate(() => document.activeElement && document.activeElement.blur());   // the keys below go to the page
  await seekTo(page, 12.34);
  await page.keyboard.press("1");                              // sheet 1, from A
  await page.keyboard.press(" ");                              // play
  await page.waitForFunction(() => !vid.paused && vid.currentTime > 12.6, null, { timeout: 10000 });
  await page.keyboard.press(" ");                              // pause
  const paused = await page.evaluate(() => vid.paused), t1 = await page.evaluate(() => vid.currentTime);
  const seeked = page.evaluate(() => new Promise((ok) => vid.addEventListener("seeked", ok, { once: true })));
  await page.keyboard.press("ArrowRight");
  await seeked;
  const t2 = await page.evaluate(() => vid.currentTime);
  await page.keyboard.press("2");                              // sheet 1, from B
  await page.focus("#vid");                                    // as after clicking the video's own controls
  await page.keyboard.press(" ");
  await page.waitForTimeout(400);
  const playing = await page.evaluate(() => !vid.paused);
  await page.keyboard.press(" ");
  await page.waitForTimeout(200);
  const pausedAgain = await page.evaluate(() => vid.paused), t3 = await page.evaluate(() => vid.currentTime);
  const seeked2 = page.evaluate(() => new Promise((ok) => vid.addEventListener("seeked", ok, { once: true })));
  await page.keyboard.press("ArrowLeft");
  await seeked2;
  await page.waitForTimeout(300);
  const t4 = await page.evaluate(() => vid.currentTime);
  check("label-upload:keys", paused && Math.abs(t2 - t1 - 5) < 0.05 && playing && pausedAgain && Math.abs(t3 - t4 - 5) < 0.05,
    { paused_by_space: paused, arrow_right_s: Math.round((t2 - t1) * 1000) / 1000, space_on_focused_video_plays: playing,
      and_pauses: pausedAgain, arrow_left_on_focused_video_s: Math.round((t4 - t3) * 1000) / 1000 });
  const csv = await exportCSV(page, out);
  const c = csv.lines.slice(1).map(l => l.split(","));
  check("label-upload:export", csv.lines[0] === CSV_HEAD && c.length === 2 && c[0][2] === "12.34" &&
    c[1][2] === (Math.round(t2 * 100) / 100).toFixed(2) && c[0][4] + c[0][5] === "1A" && c[1][4] + c[1][5] === "1B" &&
    c.every(r => r[0] === id && r[7] === "playhead" && r[8] === ""),
    { file: csv.name, csv: csv.lines });
}

async function labelLocal(page, file, out) {
  const api = await page.request.get(`${base}/api/videos`);
  check("label-local:no-backend", api.status() === 503 && (await api.json()).no_backend === true, { status: api.status() });
  await page.goto(`${base}/?mode=label`);
  await page.waitForFunction(() => /from this computer/.test(document.querySelector("#dropTitle").textContent));
  check("label-local:home", (await page.locator("#msg.on").count()) === 0,
    { drop_title: (await page.textContent("#dropTitle")).trim(), rows: (await page.textContent("#rows")).trim().slice(0, 60) });
  await page.click("#drop");
  await page.waitForURL(/label\.html\?local/);
  await page.waitForFunction(() => local && !document.querySelector("#pick").hidden);
  await page.setInputFiles("#localFile", file);
  await page.waitForFunction(() => vid.readyState >= 2, null, { timeout: 60000 });
  const name = require("path").basename(file);
  const id = name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "").slice(0, 60);
  const shown = await page.evaluate(() => ({ video, sugg, pick: !document.querySelector("#pick").hidden, src: vid.src }));
  check("label-local:opened", shown.video === id && shown.sugg === null && !shown.pick && shown.src.startsWith("blob:"),
    { video: shown.video, duration_s: await page.evaluate(() => vid.duration) });
  const moved = [];                                            // the step buttons, then the , and . keys
  for (const how of ["-5", "-1", "-0.5", "0.5", "1", "5", ",", "."]) {
    await seekTo(page, 20);
    const seeked = page.evaluate(() => new Promise((ok) => vid.addEventListener("seeked", ok, { once: true })));
    if (how === "," || how === ".") await page.keyboard.press(how); else await page.click(`#steps [data-step="${how}"]`);
    await seeked;
    moved.push(await page.evaluate(() => Math.round((vid.currentTime - 20) * 100) / 100));
  }
  check("label-local:steps", JSON.stringify(moved) === JSON.stringify([-5, -1, -0.5, 0.5, 1, 5, -0.5, 0.5]), { moved_s: moved });
  await seekTo(page, 12.34);
  await page.click('#confirms [data-b="3"]');                  // sheet 2, from B
  const csv = await exportCSV(page, out);
  const c = csv.lines.slice(1).map(l => l.split(","));
  check("label-local:export", csv.name === `${id}_labels.csv` && c.length === 1 && c[0][0] === id && c[0][2] === "12.34" &&
    c[0][4] === "2" && c[0][5] === "B" && c[0][6] === "",
    { file: csv.name, csv: csv.lines });
  await page.reload();                                         // the file is gone, the labels are kept
  await page.waitForFunction(() => local && !document.querySelector("#pick").hidden);
  await page.setInputFiles("#localFile", file);
  await page.waitForFunction(() => labels.length === 1);
  check("label-local:restored", true, {});
  await page.click("#btnPlay");                                // the play/pause button
  await page.waitForFunction(() => !vid.paused);
  await page.click("#btnPlay");
  await page.waitForFunction(() => vid.paused);
  check("label-local:play-button", true, {});
  // one sheet, stones from end B only: one button, key 1; kept for this video
  await page.selectOption("#selSheets", "1");
  await page.selectOption("#selDirs", "B");
  const one = await page.$$eval("#confirms [data-b]", bs => bs.map(b => b.dataset.b + ":" + b.textContent));
  await seekTo(page, 15);
  await page.keyboard.press("2");                              // no second button: nothing
  await page.keyboard.press("1");
  await page.waitForFunction(() => labels.length === 2);
  const added = await page.evaluate(() => labels.find(l => l.t === 15));
  await page.reload();
  await page.waitForFunction(() => local && !document.querySelector("#pick").hidden);
  await page.setInputFiles("#localFile", file);
  await page.waitForFunction(() => labels.length === 2);
  const kept = await page.evaluate(() => [$("selSheets").value, $("selDirs").value, document.querySelectorAll("#confirms [data-b]").length]);
  check("label-local:sheets-directions", one.length === 1 && one[0] === "1:✓ Sheet 1 · from B1" && added && added.sheet === "1" &&
    added.from === "B" && kept.join() === "1,B,1", { buttons: one, added, kept });
  await page.selectOption("#selSheets", "2");
  await page.selectOption("#selDirs", "AB");
  page.on("dialog", d => d.accept());
  await page.click("#btnClear");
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
    else if (flow === "label") await label(page, args[0], args[1]);
    else if (flow === "label-upload") await labelUpload(page, args[0], args[1]);
    else if (flow === "label-local") await labelLocal(page, args[0], args[1]);
    else throw new Error(`unknown flow ${flow}`);
  } catch (e) {
    check(`${flow}:exception`, false, { error: String(e).slice(0, 500) });
  }
  check("no-page-errors", errors.length === 0, { errors });
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
