// Static camera facade: the only code in the GUI that knows how to reach the static camera
// (game state) service, services/gamestate.
//
// The pages call these functions and never build a service URL themselves. Behind them is the
// camera-mode API in ../MODES_API.md (core endpoints) and services/gamestate/API.md (the
// calibration endpoints), reached on this page's own origin: the gateway forwards api/single/
// to the service, without the prefix.
"use strict";

const Single = (() => {
  const BASE = "api/single/";   // relative, so the GUI also works under a sub-path
  const v = (id) => "v=" + encodeURIComponent(id);

  // JSON call; a non-2xx answer throws an Error carrying the service's {"error": "..."} message.
  // error.noBackend: no service answered (the gateway's 503 {"no_backend": true}, or no gateway either).
  // error.status: the HTTP status (409: the video is not calibrated, 503: something is not installed).
  async function call(method, path, body) {
    let r;
    try {
      r = await fetch(BASE + path, {
        method, cache: "no-store",
        headers: { "X-CSD": "1", "Content-Type": "application/json" },   // X-CSD: the service refuses POSTs without it
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) { throw Object.assign(new Error("the GUI's server did not answer"), { noBackend: true, status: 0 }); }
    let d = null; try { d = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw Object.assign(new Error((d && d.error) || `${r.status} ${r.statusText}`),
      { noBackend: !!(d && d.no_backend), status: r.status });
    return d;
  }

  return {
    // {service, mode, ready, problems: [string], version, fake, calibration: "full"|"fake"|"unavailable"}
    health: () => call("GET", "health"),

    // [{id, name, size, duration_s, status, count, job, calibrated, fps, size_px}]
    listVideos: async () => (await call("GET", "videos")).videos,

    // Sends the file as the raw request body. onProgress(sentBytes, totalBytes).
    // Resolves to {id, name, size, duration_s}.
    // signal (an AbortSignal, optional) stops the upload: the promise then rejects with error.aborted set,
    // and the service drops the incomplete file.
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
          else reject(Object.assign(new Error((d && d.error) || `${xhr.status} ${xhr.statusText}`),
            { noBackend: !!(d && d.no_backend), status: xhr.status }));
        };
        xhr.onerror = () => reject(Object.assign(new Error("the connection to the static camera service was lost"), { status: 0 }));
        xhr.send(file);
      });
    },

    // options: {start_s?, end_s?, teams?: [red, yellow], calibration_ids?}; resolves to the Job.
    // Rejects with status 409 when the video has no confirmed calibration covering the interval.
    analyze: (id, options) => call("POST", `analyze?${v(id)}`, options || {}),

    // {state: none|queued|running|done|error|cancelled, steps: [{name, label, state, progress, note}],
    //  queue_position, result: {count}, error, log, message, job_id, interval_s, fake}
    getJob: (id) => call("GET", `job?${v(id)}`),
    cancel: (id) => call("POST", `cancel?${v(id)}`, {}),

    // moves the video, its recording and its analyses into the service's trash folder (its confirmed
    // calibrations stay, for the same recording uploaded again); resolves to {id, trash, moved}.
    // Rejects with status 409 while an analysis of it is queued or running.
    deleteVideo: (id) => call("POST", `delete?${v(id)}`, {}),

    // {id, mode, duration_s, events: [{idx, time_s, end_s, label, confidence, kind, detail}], summary, links}
    getResults: (id) => call("GET", `results?${v(id)}`),

    // the recording for <video> (Range requests; a fast-start copy when the original is fragmented)
    videoURL: (id) => BASE + `video?${v(id)}`,

    // a Results link's href (relative to the service) as a URL for this page
    linkURL: (href) => BASE + String(href).replace(/^\/+/, ""),

    // ----- calibration (services/gamestate/API.md) -----

    // {id, duration_s, fps, size_px, panels: ["left","right"], can_check, method, problems,
    //  calibrations: [record], usable: [calibration id]}
    getCalibration: (id) => call("GET", `calib?${v(id)}`),

    // the exact source frame at tSec: {id, time_s, frame_index, size_px, image_url}
    loadFrame: (id, tSec) => call("POST", `calib/frame?${v(id)}`, { time_s: tSec }),

    // a frame or record's image_url (relative to the service) as a URL for <img>
    imageURL: (imageUrl) => BASE + String(imageUrl).replace(/^\/+/, ""),

    // {valid_interval_s, panels: {left: {frame_id, template_parameters}, right: {...}}}
    // -> preview record {id, status, panels: {left: {status, reasons, overlay_lines_normalized?}, ...}}
    previewCalibration: (id, body) => call("POST", `calib/preview?${v(id)}`, body),

    // {preview_id, confirmed: true, reviewer, operator_kind: "human"|"agent"} -> confirmed record
    confirmCalibration: (id, body) => call("POST", `calib/confirm?${v(id)}`, body),

    // moves the template's hog line while keeping the house in place (needs the fitter on the service)
    hogEdit: (body) => call("POST", "calib/hog-edit", body),

    // the workbench's rink template model (window.CalibrationTemplate), served by the service so
    // the page draws exactly the camera model the service fits
    templateScriptURL: () => BASE + "calib/template.js",
  };
})();
