// Camera modes facade: one analysis at a time across the single and multi camera modes.
//
// The two services run side by side and each queues its own jobs, but the GUI lets only one
// mode analyse at a time, so two heavy pipelines never compete for the same machine (GPU,
// memory, disk). Before starting an analysis, a page asks whether the other mode has one queued
// or running (MODES_API.md: GET videos, each video's job), and keeps its Analyse button off
// while it has. A mode whose service is not running is never busy.
"use strict";

const Modes = (() => {
  const OTHER = { single: "multi", multi: "single" };
  const NAME = { single: "single camera", multi: "multi camera" };
  const PAGE = { single: "single.html", multi: "multi.html" };
  const active = (j) => !!j && (j.state === "queued" || j.state === "running");

  // {mode, name, page, video, state} for the mode's first queued or running analysis, or null
  async function busy(mode) {
    let r;
    try { r = await fetch(`api/${mode}/videos`, { cache: "no-store" }); } catch (e) { return null; }
    if (!r.ok) return null;   // includes the gateway's 503 when the service is not running
    let d = null; try { d = await r.json(); } catch (e) { return null; }
    const v = ((d && d.videos) || []).find(x => active(x.job));
    return v ? { mode, name: NAME[mode], page: PAGE[mode], video: v.id, state: v.job.state } : null;
  }

  return {
    other: (mode) => OTHER[mode],

    // the other mode's analysis, or null
    otherBusy: (mode) => busy(OTHER[mode]),

    // calls onChange(info or null) now and whenever the other mode starts or stops analysing;
    // checks every 2 s while it is busy, every 5 s otherwise
    watchOther(mode, onChange) {
      let last = "";
      (async function tick() {
        const b = await busy(OTHER[mode]);
        const key = b ? `${b.video}/${b.state}` : "";
        if (key !== last) { last = key; onChange(b); }
        setTimeout(tick, b ? 2000 : 5000);
      })();
    },

    // what to tell the user while the other mode is busy (plain text)
    message: (b) => `A ${b.name} analysis is ${b.state === "queued" ? "queued" : "running"} (${b.video}). ` +
      `Only one camera mode can analyse at a time: wait for it to finish, or cancel it on the ${b.name} page.`,
  };
})();
