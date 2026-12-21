// End-to-end test of the GUI in a real browser (Playwright, Chromium), through the gateway to the two
// camera services: pages, facades, gateway, API and (fake) pipelines together. Run it against
// scripts/dev.sh --fake, which starts both services with made-up pipelines.
//
//   NODE_PATH=<dir with node_modules/playwright> node tests/e2e.cjs BASE_URL FLOW FILE
//
// BASE_URL is the frontend, e.g. http://127.0.0.1:8000
// FLOW
//   static FILE   drop FILE on the home page as a static camera video; on the calibration page load a frame,
//                 check both cameras with the default template (the fake fitter accepts it), confirm and save,
//                 analyse; the gamesheets open: check them, open a throw in the player; delete the video
//   multi FILE    drop FILE as a multi-camera video; the player opens and the analysis runs by itself: wait for
//                 the throws, correct a verdict and restore it; delete the video
// FILE is any short video the services read (ffmpeg -f lavfi -i testsrc=size=640x360:rate=25 -t 30 -pix_fmt yuv420p clip.mp4).
// Prints one JSON line per check; exits 1 if any check failed.
const { chromium } = require("playwright");

const [base, flow, file] = process.argv.slice(2);
let failed = false;
function check(name, ok, detail) {
  if (!ok) failed = true;
  console.log(JSON.stringify({ check: name, ok, ...detail }));
}
const text = async (page, sel) => ((await page.textContent(sel)) || "").trim().replace(/\s+/g, " ");

// drop FILE on the home page and answer the camera question; resolves to the new video's id
async function upload(page, camera) {
  await page.goto(`${base}/index.html`);
  // the top bar's dot of that camera's service: ok once it has answered
  await page.waitForSelector(camera === "multi" ? "#svcMulti.ok" : "#svcStatic.ok", { timeout: 20000 });
  await page.setInputFiles("#file", file);
  await page.waitForSelector(".camopt");
  check(`${camera}:question`, (await text(page, "#dropTitle")) === "How was this game filmed?", { title: await text(page, "#dropTitle") });
  await page.click(`.camopt[data-cam="${camera}"]`);
  const next = camera === "multi" ? "player" : "calibrate";
  await page.waitForURL(new RegExp(`/${next}\\.html\\?`), { timeout: 60000 });
  const u = new URL(page.url());
  check(`${camera}:opens-${next}`, u.searchParams.get("cam") === camera, { url: page.url() });
  return u.searchParams.get("v");
}

// the video's card on the home page: its menu's "Delete video…", then the dialog
async function remove(page, camera, vid) {
  await page.goto(`${base}/index.html`);
  const key = `${camera}/${vid}`, del = `button[data-del="${key}"]`;
  await page.waitForSelector(del, { state: "attached", timeout: 20000 });
  const pop = await page.$eval(del, b => b.closest(".menu").id);
  await page.click(`[data-pop="${pop}"]`);
  await page.click(del);
  await page.waitForSelector("#delDlg[open]");
  await page.click("#delOk");
  await page.waitForFunction(() => /was deleted|Could not|cannot/.test(document.getElementById("msg").textContent +
    document.getElementById("delMsg").textContent), null, { timeout: 20000 });
  const m = await text(page, "#msg");
  check(`${camera}:delete`, /was deleted/.test(m), { msg: m || await text(page, "#delMsg") });
  await page.waitForFunction((sel) => !document.querySelector(sel), del, { timeout: 20000 });
}

async function staticFlow(page) {
  const vid = await upload(page, "static");
  await page.waitForSelector("#calCanvas");
  await page.waitForFunction(() => /Save a calibration first/.test(document.getElementById("runHint").textContent), null, { timeout: 20000 });
  check("static:not-calibrated", await page.isDisabled("#runBtn"), { hint: await text(page, "#runHint") });
  await page.fill("#calTime", "2");
  await page.click("#calLoad");
  await page.waitForFunction(() => /Frame loaded|Cannot/.test(document.getElementById("calMsg").textContent), null, { timeout: 30000 });
  check("static:frame", /Frame loaded/.test(await text(page, "#calMsg")), { msg: await text(page, "#calMsg") });
  await page.click("#calCheck");
  await page.waitForFunction(() => /passed|did not pass|failed/i.test(document.getElementById("calMsg").textContent), null, { timeout: 30000 });
  check("static:check", !(await page.isHidden("#calReview")), { msg: await text(page, "#calMsg") });
  await page.fill("#calOperator", "e2e");
  await page.check("#calConfirm");
  await page.click("#calSave");
  await page.waitForFunction(() => /Calibration saved|Cannot save/.test(document.getElementById("calMsg").textContent), null, { timeout: 30000 });
  check("static:saved", /Calibration saved/.test(await text(page, "#calMsg")), { saved: await text(page, "#calSaved") });
  await page.waitForFunction(() => !document.getElementById("runBtn").disabled, null, { timeout: 20000 });
  await page.fill("#teamRed", "CAN");
  await page.fill("#teamYellow", "SWE");
  await page.click("#runBtn");
  await page.waitForURL(/\/sheets\.html\?/, { timeout: 180000 });
  await page.waitForSelector(".gs, .empty", { timeout: 20000 });
  const sheets = await page.$$eval(".gs", a => a.length);
  check("static:gamesheets", sheets > 0, { sheets, ends: await page.$$eval(".endhd h2", h => h.map(x => x.textContent)) });
  check("static:tabs", ((await page.getAttribute("#tabCal", "href")) || "").includes("calibrate.html") &&
    ((await page.getAttribute("#tabShots", "href")) || "").includes("sheets.html"), {});
  await page.click(".gs");
  await page.waitForURL(/\/player\.html\?/, { timeout: 20000 });
  await page.waitForSelector("#list .row.sel", { timeout: 20000 });
  check("static:player", /^Throw 1/.test(await text(page, "#now")) && /After throw 1/.test(await text(page, "#sideTitle")),
    { now: await text(page, "#now"), side: await text(page, "#sideTitle") });
  await page.keyboard.press("ArrowRight");
  check("static:next", /^Throw 2/.test(await text(page, "#now")), { now: await text(page, "#now") });
  await remove(page, "static", vid);
}

async function multiFlow(page) {
  const vid = await upload(page, "multi");
  check("multi:no-calibrate-tab", (await page.getAttribute("#tabCal", "aria-disabled")) === "true", {});
  await page.waitForSelector("#list .row", { timeout: 180000 });
  const n = Number(await text(page, "#listCount"));
  check("multi:throws", n > 0, { throws: n, analysis: await text(page, "#anaLine") });
  await page.click("#list .row");
  await page.waitForSelector("#sideBody img");
  check("multi:clip", /^Clip c_/.test(await text(page, "#sideTitle")), { side: await text(page, "#sideTitle") });
  await page.click('#sideBody button[data-verdict="false"]');
  await page.waitForFunction((n) => Number(document.getElementById("listCount").textContent) === n - 1, n, { timeout: 20000 });
  check("multi:correct", true, {});
  await page.check("#showClips");
  await page.click("#list .row");
  await page.click('#sideBody button[data-verdict="null"]');
  await page.waitForFunction((n) => Number(document.getElementById("listCount").textContent) === n, n, { timeout: 20000 });
  check("multi:restore", true, {});
  await page.uncheck("#showClips");
  await remove(page, "multi", vid);
}

(async () => {
  if (!base || !["static", "multi"].includes(flow) || !file) {
    console.error("usage: node tests/e2e.cjs BASE_URL static|multi FILE"); process.exit(2);
  }
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  try {
    if (flow === "static") await staticFlow(page); else await multiFlow(page);
  } catch (e) {
    check(`${flow}:run`, false, { error: String(e) });
  }
  check(`${flow}:no-page-errors`, !errors.length, { errors });
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
