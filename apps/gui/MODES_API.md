# Camera services: the API the GUI expects

A video is added as filmed by a **static camera** or as **multi-camera** footage (the question on
the home page), and lives on that camera's service:

| camera (`cam`) | mode | pages | facade | service | gateway prefix | default address |
|---|---|---|---|---|---|---|
| `static` | `single` | `calibrate.html`, `sheets.html`, `player.html` | `web/facades/single.js` | `services/gamestate` | `/api/single/` | `http://csd-single:8102` (`CSD_SINGLE_URL`) |
| `multi` | `multi` | `player.html` | `web/facades/multi.js` | `services/llm-video` | `/api/multi/` | `http://csd-multi:8103` (`CSD_MULTI_URL`) |

The home page lists both services' videos. A video's pages name it by id and camera,
`?v=<id>&cam=static|multi`, since each service has its own ids (`web/cams.js`).

The gateway strips the prefix: `GET /api/single/videos` reaches the static camera service as
`GET /videos`. As for the detector ([API.md](API.md)), the pages never build a service URL
themselves; they call their facade, and the facade calls the endpoints below. While a service
does not answer, the gateway answers its prefix with 503 and
`{"error": "no static camera service is running at ...", "no_backend": true}` (or *multi-camera*), and
the facade marks the error `noBackend` so the page can say so.

The GUI lets only one service analyse at a time: `web/facades/modes.js` reads the other
service's `videos` (a video whose `job` is `queued` or `running` makes it busy) and the pages keep
*Analyse* off while it is busy (a multi-camera upload then waits to be started from its player).
The services themselves do not check each other.

Both services answer the same core endpoints, so the home page and the player share one shape
of code. Each
service documents what it adds (calibration, review, options) in its own `API.md`.

## Transport

* JSON unless noted; errors are a 4xx/5xx status with `{"error": "message for a person"}`.
* POSTs must carry `X-CSD: 1` (a page on another site cannot send it without CORS); a service
  refuses a POST without it (403).
* `v` is a video id: the uploaded file's name without its extension, every run of characters
  other than `A–Z a–z 0–9 _ -` replaced by `_`, trimmed of `_`/`-`, at most 60 characters
  (`video` if empty), with `_2`, `_3`… appended when taken (ignoring case). Same rule as the
  detector backend.

## Core endpoints (paths relative to the prefix)

| method and path | answer |
|---|---|
| `GET health` | `{"service", "mode": "single"\|"multi", "ready": bool, "problems": [string], "version"}` |
| `GET videos` | `{"videos": [Video]}` |
| `POST upload?name=<file name>` | body is the raw file (not a form); `{"id", "name", "size"}` |
| `POST analyze?v=<id>` | JSON body of options (may be `{}`); answers Job, 409 when the video is not ready (e.g. not calibrated) |
| `GET job?v=<id>` | Job, or `{"state": "none"}` |
| `POST cancel?v=<id>` | Job |
| `POST delete?v=<id>` | `{"id", "trash", "moved": [path]}`: moves the video and what was made from it into the service's trash folder (nothing is erased); 409 while it is queued or being analysed |
| `GET results?v=<id>` | Results; 404 when there are none |
| `GET video?v=<id>` (and `HEAD`) | the video file, answering `Range` (206) |

`health.ready` is false when something the analysis needs is missing (model weights, an API
key, ffmpeg…); `problems` says what, in words a person can act on. A page shows them and
keeps everything that does not need them working (listing, upload, results of earlier runs).

### Video

| field | type | meaning |
|---|---|---|
| `id` | string | video id |
| `name` | string | original file name |
| `size` | integer or null | bytes |
| `duration_s` | number or null | |
| `status` | string | short human status, e.g. `uploaded`, `calibrated`, `analysed` |
| `count` | integer or null | events in the latest results; null: no results |
| `job` | Job or null | latest job since the service started |

### Job

The detector's Job shape (see [API.md](API.md)):
`{"state": "queued"|"running"|"done"|"error"|"cancelled", "steps": [{"name", "label", "state", "progress", "note"?}], "queue_position", "result": {"count"} or null, "error", "log": [string]}`.
The page polls `job` once a second while `state` is `queued` or `running`.

### Results

```json
{"id": "game1", "mode": "single", "duration_s": 840.0,
 "events": [
   {"idx": 0, "time_s": 184.2, "end_s": 196.0, "label": "Throw 1 · yellow",
    "confidence": 0.82, "kind": "throw", "detail": {}}
 ],
 "summary": {}, "links": []}
```

| Event field | meaning |
|---|---|
| `idx` | number from 0, in time order |
| `time_s` | when the event starts in the video (the player seeks there) |
| `end_s` | optional end |
| `label` | short text for the list |
| `confidence` | 0–1 or null |
| `kind` | `throw` or another service-defined kind |
| `detail` | service-specific data the page shows for the selected event (trajectory, board, model reason…) |

`summary` is service-specific data for the whole video; `links` is a list of
`{"label", "href"}` to extra service pages or files (href relative to the prefix).
