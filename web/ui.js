// Shared page behaviour: the light/dark theme and the popovers (the "?" help boxes).
// Load it in <head> so a saved theme applies before the page is drawn.
"use strict";
(() => {
  const KEY = "csd-theme", root = document.documentElement;
  const dark = matchMedia("(prefers-color-scheme: dark)");
  let saved = null; try { saved = localStorage.getItem(KEY); } catch (e) { /* not kept */ }
  if (saved === "light" || saved === "dark") root.dataset.theme = saved;
  const isDark = () => root.dataset.theme ? root.dataset.theme === "dark" : dark.matches;
  function label() {
    document.querySelectorAll("[data-theme-toggle]").forEach(b =>
      b.setAttribute("aria-label", isDark() ? "Switch to light mode" : "Switch to dark mode"));
  }

  // a [data-pop="ID"] button shows or hides the element #ID; Esc or a click outside closes it
  function closeAll(except) {
    document.querySelectorAll("[data-pop]").forEach(b => {
      if (b === except) return;
      const p = document.getElementById(b.dataset.pop);
      if (p && !p.hidden) { p.hidden = true; b.setAttribute("aria-expanded", "false"); }
    });
  }
  document.addEventListener("click", (e) => {
    const t = e.target.closest("[data-theme-toggle]");
    if (t) {
      const next = isDark() ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem(KEY, next); } catch (err) { /* not kept */ }
      label(); closeAll(null);
      return;
    }
    const b = e.target.closest("[data-pop]");
    if (b) {
      const p = document.getElementById(b.dataset.pop);
      closeAll(b);
      if (p) { p.hidden = !p.hidden; b.setAttribute("aria-expanded", String(!p.hidden)); }
      return;
    }
    if (!e.target.closest(".pop")) closeAll(null);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeAll(null); });
  document.addEventListener("DOMContentLoaded", label);
  dark.addEventListener("change", label);
})();

// The tabs in the top bar of a video's pages (#tabCal, #tabShots): point them at `id`.
// The Shots tab opens the gamesheets (sheets.html), from which a sheet opens the player at that shot.
// hasShots false: the Shots tab is off (the video never went through detection). id null: all off.
// A multi-camera video (multicam.js) has no calibration and no gamesheets: Calibrate is off and Shots
// opens the player.
function videoTabs(id, hasShots) {
  const v = id ? "?v=" + encodeURIComponent(id) : "";
  const multi = typeof MultiCam !== "undefined" && MultiCam.isMulti(id);
  [["tabCal", "calibrate.html"], ["tabShots", multi ? "player.html" : "sheets.html"]].forEach(([tid, page]) => {
    const a = document.getElementById(tid);
    if (!a) return;
    const off = !id || (tid === "tabShots" && !hasShots && !multi) || (tid === "tabCal" && multi);
    if (off) { a.removeAttribute("href"); a.setAttribute("aria-disabled", "true"); }
    else { a.href = page + v; a.removeAttribute("aria-disabled"); }
    if (tid === "tabShots") a.title = multi ? "The preloaded shots" : off ? "No shots yet: calibrate the video and run detection" : "The detected shots";
    if (tid === "tabCal") a.title = multi ? "Multi-camera videos are not calibrated" : "";
  });
}
