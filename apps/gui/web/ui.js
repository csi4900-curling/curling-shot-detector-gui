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

// The tabs in the top bar of a video's pages (#tabCal, #tabShots): point them at video `id` of camera `cam`
// ("static" or "multi", see cams.js). The Shots tab opens a static video's gamesheets (sheets.html), from
// which a sheet opens the player at that throw, and a multi-camera video's player. A multi-camera video
// is not calibrated: its Calibrate tab is off. hasShots false: a static video's Shots tab is off (it has
// not been analysed yet). id null: all off.
function videoTabs(id, cam, hasShots) {
  const multi = cam === "multi";
  const q = id ? `?v=${encodeURIComponent(id)}&cam=${multi ? "multi" : "static"}` : "";
  [["tabCal", "calibrate.html"], ["tabShots", multi ? "player.html" : "sheets.html"]].forEach(([tid, page]) => {
    const a = document.getElementById(tid);
    if (!a) return;
    const off = !id || (tid === "tabShots" && !hasShots && !multi) || (tid === "tabCal" && multi);
    if (off) { a.removeAttribute("href"); a.setAttribute("aria-disabled", "true"); }
    else { a.href = page + q; a.removeAttribute("aria-disabled"); }
    if (tid === "tabShots") a.title = multi ? "The throws the vision model found"
      : off ? "No throws yet: calibrate the video and analyse it" : "The gamesheets of the analysed throws";
    if (tid === "tabCal") a.title = multi ? "Multi-camera videos are not calibrated" : "Calibrate the rink and analyse";
  });
}
