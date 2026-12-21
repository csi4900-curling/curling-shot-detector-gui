// Multi-camera facade: the only code in the GUI that knows how to reach the LLM video service.
//
// The pages (index.html, player.html) call these functions and never build a service URL themselves.
// Behind them is the API in ../../MODES_API.md (mode "multi") plus the extras in services/llm-video/API.md, reached
// on this page's own origin: the gateway forwards api/multi/ to the service with the prefix
// stripped. Same shape as backend.js.
"use strict";

const Multi = (() => {
  const BASE = "api/multi/";   // relative, so the GUI also works under a sub-path
  const v = (id) => "v=" + encodeURIComponent(id);

  // JSON call; a non-2xx answer throws an Error carrying the service's {"error": "..."} message.
  // error.noBackend: no service answered (the gateway's 503 {"no_backend": true}, or no gateway).
  // error.status: the HTTP status.
  async function call(method, path, body) {
    let r;
    try {
      r = await fetch(BASE + path, {
        method, cache: "no-store",
        headers: { "X-CSD": "1", "Content-Type": "application/json" },   // the service refuses POSTs without X-CSD
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) { throw Object.assign(new Error("the GUI's server did not answer"), { noBackend: true, status: 0 }); }
    let d = null; try { d = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) {
      throw Object.assign(new Error((d && d.error) || `${r.status} ${r.statusText}`),
        { noBackend: !!(d && d.no_backend), status: r.status });
    }
    return d;
  }

  return {
    // {service, mode, ready, problems: [string], version, fake, defaults: {backend, endpoint, gemini_endpoint,
    //  model, gemini_model, mode, fps, concurrency, thinking}, backends: {openai: {endpoint, reachable, models,
    //  error, key}, gemini: {endpoint, key, paid, model}}, pipeline}
    // endpoint (optional): check that OpenAI-compatible URL instead of the default one.
    health: (endpoint) => call("GET", "health" + (endpoint ? "?endpoint=" + encodeURIComponent(endpoint) : "")),

    // [{id, name, size, duration_s, status, count, job}]
    listVideos: async () => (await call("GET", "videos")).videos,

    // Sends the file as the raw request body. onProgress(sentBytes, totalBytes). Resolves to {id, name, size}.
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
        xhr.onerror = () => reject(Object.assign(new Error("the connection to the service was lost"), { status: 0 }));
        xhr.send(file);
      });
    },

    // options: {backend: "openai"|"gemini", endpoint, model, mode: "sheet"|"frames", fps, concurrency,
    //  thinking: "on"|"off", reuse, resume, api_key (used for this run only, never stored)}.
    // Resolves to the Job; 409 (error.status) when it cannot run now, with the reason.
    analyze: (id, options) => call("POST", `analyze?${v(id)}`, options || {}),

    // {state: none|queued|running|done|error|cancelled, steps: [{name, label, state, progress, note, detail}],
    //  queue_position, result: {count, clips, errors, pending, status}, error, log, options, run_dir, ...}
    getJob: (id) => call("GET", `job?${v(id)}`),

    cancel: (id) => call("POST", `cancel?${v(id)}`),

    // moves the video and its runs into the service's trash folder; resolves to {id, trash, moved}.
    // Rejects with status 409 while it is queued or being analysed.
    deleteVideo: (id) => call("POST", `delete?${v(id)}`),

    // Results ({id, mode, duration_s, events, summary, links}), or null when the video has none yet.
    async getResults(id) {
      try { return await call("GET", `results?${v(id)}`); }
      catch (e) { if (e.status === 404 && !e.noBackend) return null; throw e; }
    },

    // Override the model's verdict on one clip (true/false), or restore it (null). Resolves to the new Results.
    setVerdict: (id, clip, verdict) => call("POST", `label?${v(id)}`, { clip, verdict }),

    // The video file for <video> (answers Range).
    videoURL: (id) => BASE + `video?${v(id)}`,

    // A link the service gave (event.detail.sheet, results.links[].href): relative to the service.
    url: (href) => BASE + href,

    // The contact sheet image of a clip.
    sheetURL: (id, clip) => BASE + `sheet?${v(id)}&clip=${encodeURIComponent(clip)}`,
  };
})();
