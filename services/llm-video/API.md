# Multi-camera service API (`services/llm-video`)

This service implements the core endpoints of
[apps/gui/MODES_API.md](../../apps/gui/MODES_API.md) for mode `multi`, plus the extras below.
The gateway forwards the browser's `api/multi/<path>` to the service as `/<path>` (the service
also accepts the unstripped `/api/multi/<path>`). The pages reach it only through
`apps/gui/web/facades/multi.js` (home page and player).

Transport as in MODES_API.md: JSON unless noted, errors are `{"error": "..."}` with a 4xx/5xx
status, every POST needs `X-CSD: 1` (403 otherwise; a `Sec-Fetch-Site` other than
`same-origin`/`none` is refused too), `v` is a video id.

## Core endpoints

| method and path | answer |
|---|---|
| `GET health[?endpoint=<url>]` | Health (below); `endpoint` checks that OpenAI-compatible URL instead of the default |
| `GET videos` | `{"videos": [Video]}` |
| `POST upload?name=<file name>` | raw body; `{"id", "name", "size"}`; 415 not a video type or unreadable (ffprobe), 400 empty or interrupted, 411 no `Content-Length`, 413 over `CSD_MAX_UPLOAD_BYTES`, 507 disk full |
| `POST analyze?v=<id>` | JSON options (below); answers Job; 409 when it cannot run now (the reason says what is missing) or the video is already queued/running; 400 bad options |
| `GET job?v=<id>` | Job, or `{"state": "none"}` |
| `POST cancel?v=<id>` | Job (`cancel_requested: true` until the pipeline has stopped, then `state: "cancelled"`) |
| `POST delete?v=<id>` | `{"id", "trash", "moved"}`: moves the video, its metadata and its runs into `media/.trash/<id>-<time>/` (`media/` and `runs/` inside, as they were; nothing is erased); 409 while it is queued or being analysed |
| `GET results?v=<id>` | Results; 404 when none |
| `GET video?v=<id>` and `HEAD` | the uploaded file, single `Range` requests (206, 416) |

### Analyze options (all optional)

| key | default | meaning |
|---|---|---|
| `backend` | `CSD_LLM_BACKEND` (`openai`) | `openai`: an OpenAI-compatible `/chat/completions` server (local llama.cpp / unsloth, `src/gpu_lb.py`); `gemini`: Google AI Studio |
| `endpoint` | `CSD_LLM_ENDPOINT` (`http://127.0.0.1:8888/v1`), or `CSD_GEMINI_ENDPOINT` for Gemini | base URL |
| `model` | `CSD_LLM_MODEL`; empty: the model the server has loaded (Gemini: `CSD_GEMINI_MODEL`) | model id |
| `mode` | `CSD_LLM_MODE` (`sheet`) | `sheet`: one contact sheet per clip; `frames`: the clip's frames. `video` is refused (400): the cut clip set has no video files |
| `fps` | `CSD_LLM_FPS` (1) | frame rate for `frames` |
| `concurrency` | `CSD_LLM_CONCURRENCY` (1) | requests at once, 1–32 |
| `thinking` | `CSD_LLM_THINKING` (`on`) | `on`/`off` (Qwen3-style `enable_thinking`) |
| `reuse` | `true` | classify the clip set of the video's newest complete run instead of cutting the video again |
| `resume` | `true` | continue the newest unfinished batch (same backend and input mode; same model when one is given) instead of starting a new one |
| `api_key` | the service's `OPENAI_API_KEY` / `GEMINI_API_KEY` | a key for this run only: passed to the pipeline in its environment, never written to a file, a log or an answer |

### Job

The contract's Job plus `options` (as validated, with `api_key_given` instead of the key),
`run_dir`, `batch`, `created_at`, `started_at`, `finished_at`, `cancel_requested`. Steps, in
order: `split` (10 s clips), `frames`, `stones` (YOLO), `cuts` (camera cuts), `cutconf` (YOLO on
the cut frames), `clips` (the clip set), `sheets` (contact sheets), `classify` (the vision
model). Each has `state` (`pending`/`running`/`done`/`error`), `progress` 0–1, and optionally
`note` (e.g. `reused`, `12 cuts detected`, `5 throws of 40 clips`) and `detail` (`12/40`).
`result` is `{"count": throws, "clips", "errors", "pending", "status"}`. One job runs at a time;
others wait (`queue_position`).

### Results

`mode` is `"multi"`; `duration_s` is the source video's length (ffprobe). One event per clip of
the run's `cut_clips_final/`, in time order:

* `time_s`, `end_s`: the clip's first and last sampled frame on the **source video's**
  timeline, from the manifest's `source_frames` and `config.fps`
  (`(first - 1) / fps`, `last / fps`), as the desktop Watch tab places them.
* `kind`: `throw` when the effective verdict (your correction, else the model's) is yes;
  `clip` otherwise (no throw, an error, or not classified yet). Throws are labelled
  `Throw 1`, `Throw 2`… in time order; other clips `c_012 · no throw` / `· error` /
  `· not classified`. The page lists throws and can show the other clips too.
* `confidence`: the model's confidence in its own verdict, null after a correction.
* `detail`: `clip`, `sheet` (href of the contact sheet, relative to the prefix),
  `model_verdict`, `overridden`, `override`, `confidence`, `reason`, `description`, `error`,
  `thinking` (the model's reasoning, cut at 4000 characters), `input_mode_used`, `latency_s`,
  `finish_reason`, `tokens`, `cut` (`cut_time_s`, `source`, `from_clip`, `anchor_frame`,
  `n_frames`).

`summary`: `run_dir` (name under the runs folder), `batch`, `batch_status`
(`running`/`paused`/`done`), `backend`, `endpoint`, `model`, `mode`, `fps`, `concurrency`,
`fake`, `created_at`, `updated_at`, `elapsed_s`, `n_clips`, `n_throws`, `n_no`, `n_errors`,
`n_pending`, `n_overridden`. `links`: `[{"label": "Model answers (JSON)", "href": "raw?v=<id>"}]`.

### Video

As in the contract. `status` is one of `uploaded`, `queued`, `analysing`, `clips ready`
(clip set built, never classified), `analysed`, `partly analysed` (some clips errored or
the batch was cancelled), `failed`. `count` is the number of throws in the latest results.

### Health

`{"service": "llm-video", "mode": "multi", "ready", "problems", "version", "fake",
"defaults": {backend, endpoint, gemini_endpoint, model, gemini_model, mode, fps, concurrency,
thinking}, "backends": {"openai": {endpoint, reachable, models, error, key}, "gemini":
{endpoint, key, paid, model}}, "pipeline": {python, weights, ffmpeg}}`. `key` fields only say
whether a key is set. `problems` names, in words: the fake pipeline when it is on; a missing
pipeline interpreter or modules (`uv sync`); ffmpeg/ffprobe; the YOLO weights; no answer from
the default model endpoint, or no Gemini key when Gemini is the default. `ready` is false when
a new video cannot be analysed end to end.

## Extras

| method and path | answer |
|---|---|
| `GET sheet?v=<id>&clip=<c_NNN>` | the clip's contact sheet (JPEG) from the latest run; 404 unknown clip |
| `POST label?v=<id>` | body `{"clip": "c_012", "verdict": true\|false\|null}`: correct the model's verdict on one clip (`null` restores it); answers the new Results. Saved as `gui_batches/<batch>.overrides.json`, the desktop Watch tab's file |
| `GET raw?v=<id>` | the latest batch as stored (every model answer in full, its settings without keys, and the overrides), as a download |
