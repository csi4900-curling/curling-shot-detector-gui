// Backend facade: the only code in the GUI that knows how to reach the backend.
//
// The pages call these functions and never build a backend URL themselves. Behind them is
// the HTTP API in ../API.md, reached on this page's own origin: the gateway (nginx) forwards
// api/ to the backend. To put the GUI in front of another detection engine, give that
// engine the same API, or change the functions below to call the engine's own.
"use strict";

const Backend = (() => {
  const BASE = "api/";   // relative, so the GUI also works under a sub-path
  const v = (id) => "v=" + encodeURIComponent(id);

  // JSON call; a non-2xx answer throws an Error carrying the backend's {"error": "..."} message.
  // error.noBackend: no backend answered (the gateway's 503 {"no_backend": true}, or no gateway either).
  async function call(method, path, body) {
    let r;
    try {
      r = await fetch(BASE + path, {
        method, cache: "no-store",
        headers: { "X-CSD": "1", "Content-Type": "application/json" },   // X-CSD: the backend refuses POSTs without it
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) { throw Object.assign(new Error("the GUI's server did not answer"), { noBackend: true }); }
    let d = null; try { d = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw Object.assign(new Error((d && d.error) || `${r.status} ${r.statusText}`), { noBackend: !!(d && d.no_backend) });
    return d;
  }

  return {
    // [{id, source, source_name, size, proxy, gates, duration_s, shots, stale, job}]
    listVideos: async () => (await call("GET", "videos")).videos,

    // Sends the file as the raw request body. onProgress(sentBytes, totalBytes).
    // Resolves to {id, source}; the backend starts making the proxy right away.
    // signal (an AbortSignal, optional) stops the upload: the promise then rejects with error.aborted
    // set, and the backend drops the incomplete file (API.md: 400, interrupted).
    uploadVideo(file, onProgress, signal) {
      return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();   // fetch() cannot report upload progress
        if (signal) {
          if (signal.aborted) { reject(Object.assign(new Error("upload cancelled"), { aborted: true })); return; }
          signal.addEventListener("abort", () => xhr.abort(), { once: true });
        }
        xhr.onabort = () => reject(Object.assign(new Error("upload cancelled"), { aborted: true }));
        xhr.open("POST", BASE + "upload?name=" + encodeURIComponent(file.name));
        xhr.setRequestHeader("X-CSD", "1");
        xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded, e.total); };
        xhr.onload = () => {
          let d = null; try { d = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
          if (xhr.status === 200 && d && d.id) resolve(d);
          else reject(new Error((d && d.error) || `${xhr.status} ${xhr.statusText}`));
        };
        xhr.onerror = () => reject(new Error("the connection to the backend was lost"));
        xhr.send(file);
      });
    },

    // JPEG for the calibration editor, 1280x720. mode: "median" (people removed),
    // "frame" (at tSec) or "trail" (what moved during the 10 s after tSec).
    frameURL: (id, mode, tSec) => BASE + `frame?${v(id)}&mode=${encodeURIComponent(mode)}` +
      (tSec === undefined ? "" : `&t=${Math.round(tSec)}`),

    // The video file for <video>: kind "proxy" (640x360 H.264 MP4) or "source" (as uploaded).
    videoURL: (id, kind) => BASE + `video?${v(id)}&kind=${encodeURIComponent(kind)}`,

    // {id, calib (or null), duration_s, proxy_size, frame_size, defaults, gate_defaults, others, shots, job, ...}
    getCalibration: (id) => call("GET", `calib?${v(id)}`),

    // gates and houses in proxy pixels (see API.md) for the first camera segment, or, with segments
    // ([{start_s, end_s, note, gates, houses}]), every segment (gates and houses are then ignored).
    // houses undefined: the file's houses are kept. Resolves to {changed, path, calib, gates, houses}.
    saveCalibration: (id, gates, notes, houses, segments) => call("POST", `calib?${v(id)}`,
      segments ? { segments, notes } : houses === undefined ? { gates, notes } : { gates, notes, houses }),

    // queue proxy (if missing) -> detection -> stone check -> positions -> summary; resolves to the job (see getJob)
    startDetection: (id) => call("POST", `process?${v(id)}`),

    // moves the video and everything made from it (proxy, calibration, shots, positions) out of the
    // backend's list, into its trash folder; resolves to {id, trash, moved}. Refused while a job runs.
    deleteVideo: (id) => call("POST", `delete?${v(id)}`),

    // {state: none|queued|running|done|error, full, steps: [{name, label, state, progress, note}],
    //  log, error, result: {shots}, rerun, queue_position}
    getJob: (id) => call("GET", `job?${v(id)}`),

    // {id, duration_s, shots: [{shot_idx, time_s, confidence, sheet, direction, t_cross,
    //   t_release?, conf_motion?, stone_score?}]}  (time_s = estimated release time)
    getShots: (id) => call("GET", `shots?${v(id)}`),

    // settled stone positions: {video, houses, shots: [{shot_idx, status, t_settle, house, end,
    //   stones: [{x_m, y_m, r_m, in_house, conf, px, colour?, change?}], sheet_stones?, paths?}], ends: [...]};
    //   null when there are none yet. sheet_stones and paths (optional) feed the gamesheets.
    async getPositions(id) {
      try { return await call("GET", `positions?${v(id)}`); }
      catch (e) { if (/no stone positions/.test(e.message)) return null; throw e; }
    },

    // every video that has results: [{id, duration_s, shots}]
    listShots: async () => (await call("GET", "shots")).videos,
  };
})();
