# Backend API used by the GUI

This is the contract between the frontend and a detection backend. The pages never call the
backend directly: they call `web/facades/backend.js`, and the facade calls these endpoints.
Any backend that answers them as described here works with the GUI. The backend in this
project (`backend/api/server.py`) is the reference implementation.

To plug in another engine, either:
* serve this API from it (or put a thin adapter in front of it), or
* keep its own API and change the functions in `web/facades/backend.js`, which return the
  shapes described below.

## Transport

* The browser only talks to the frontend's origin. The gateway (nginx) forwards every
  request under `/api/` to `CSD_BACKEND_URL` unchanged: same path, query, headers and
  body, including the browser's `Host` header. The backend needs no CORS.
* Answers are JSON unless noted. An error is a 4xx/5xx status with `{"error": "message"}`;
  the GUI shows the message to the user as is, so write it for a person.
* The facade sends `X-CSD: 1` with every call it makes itself (not with the frame images and
  videos, which the browser loads from the URLs the facade builds). A backend may require it
  on POST (this one does): a page on another web site cannot send it without CORS.
* This backend also refuses requests whose `Sec-Fetch-Site` header is set and is not
  `same-origin` or `none`, and requests addressed to a host name other than localhost, an IP
  address or a name in its `CSD_ALLOWED_HOSTS` (protection against DNS rebinding). Neither
  is required by the GUI.
* While no backend answers, the gateway itself answers every `/api/` request with 503 and
  `{"error": "no backend is running at ...", "no_backend": true}`. The facade marks that
  error (`error.noBackend`), and the pages say that no backend is running.
  A backend's own errors pass through unchanged, so it should not use `no_backend`.
* `v` is a video id: the video's file name without its extension. Ids are case-sensitive.

## Coordinates

Calibrations are in pixels of the 640×360 *proxy* frame: x to the right, y down, origin at
the top-left corner. Frames sent to the editor are 1280×720, exactly twice that size, so
the editor halves every click. Videos of any size or aspect ratio are scaled to 640×360.

## Endpoints

| method and path | answer | used by |
|---|---|---|
| `GET /api/videos` | `{"videos": [Video]}` | home page, player |
| `POST /api/upload?name=<file name>` | `{"id", "source"}` | home page |
| `POST /api/delete?v=` | `{"id", "trash", "moved"}` | home page |
| `GET /api/frame?v=&mode=&t=` | JPEG, 1280×720 | editor |
| `GET /api/calib?v=` | CalibrationInfo | editor |
| `POST /api/calib?v=` | SaveResult | editor |
| `POST /api/process?v=` | Job | editor |
| `GET /api/job?v=` | Job, or `{"state": "none"}` | editor |
| `GET /api/shots?v=` | Shots | editor, gamesheets |
| `GET /api/shots` | `{"videos": [Shots]}` | player |
| `GET /api/positions?v=` | Positions | player |
| `GET /api/video?v=&kind=` (and `HEAD`) | the video file | player |

### `GET /api/videos`

Every video the backend has, in display order.

| field | type | meaning |
|---|---|---|
| `id` | string | video id |
| `source` | string or null | where the original is on the backend (shown under the id; null: no original, only a proxy) |
| `source_name` | string or null | the original's file name, to notice a video being uploaded twice |
| `size` | integer or null | the original's size in bytes, same purpose |
| `duration_s` | number or null | length in seconds, null if unknown |
| `gates` | integer or null | sheets in its calibration; null: not calibrated |
| `shots` | integer or null | deliveries found by the last run; null: never run |
| `stale` | boolean | the calibration changed after the last run |
| `job` | Job or null | its latest job since the backend started |

### `POST /api/upload?name=<file name>`

The request body is the file itself (not a form), with `Content-Length`. The answer
`{"id": "...", "source": "..."}` comes when the whole file has arrived and is readable as
a video; the GUI then opens the editor on `id`. The backend should start preparing the
video right away (this one makes the proxy, as a job with `full: false`), since the user
calibrates next.

Ids: the file name without its extension, with every run of characters other than
`A–Z a–z 0–9 _ -` replaced by `_`, `_` and `-` trimmed from both ends, at most 60
characters (`video` if nothing is left); if the id is taken (ignoring case), `_2`, `_3`, …
is appended. The home page repeats this rule to notice a file that is already uploaded.

Errors the GUI expects: 415 (not a video type, or unreadable), 400 (empty or interrupted).

### `POST /api/delete?v=<id>`

Takes the video off the list, with everything made from it: original, proxy, calibration, shots,
stone positions, run folders and cached frames. Nothing should be erased: this backend moves the
files to `data/trash/<id>-<time>/`, keeping their paths, and answers
`{"id", "trash": "data/trash/<id>-<time>", "moved": [paths]}`. Putting the files back restores
the video; deleting that folder frees the space. The id is free again for a new upload.

Errors the GUI expects: 404 (unknown video), 409 (a job for it is queued or running). A backend
without this route answers 404 `no such API route`, and the home page says it cannot delete.

### `GET /api/frame?v=<id>&mode=<mode>&t=<seconds>`

A JPEG of 1280×720 for the editor's background:
* `median`: a picture without people (the median of frames spread over the video); `t` is
  ignored. It may take several seconds the first time.
* `frame`: the frame at `t`.
* `trail`: the frame at `t + 5 s`, with what moved during the 10 s after `t` drawn over it,
  so the path of a sliding stone shows.

### `GET /api/calib?v=<id>` — CalibrationInfo

| field | type | meaning |
|---|---|---|
| `calib` | Calibration or null | the saved calibration |
| `duration_s` | number or null | length, for the editor's time slider |
| `defaults` | `{"back_px", "fwd_px", "squash"}` | values for a sheet drawn from scratch |
| `gate_defaults` | same keys | values to assume when a saved gate leaves a key out |
| `stone_per_sheet_width` | number | stone diameter / sheet width (0.29 / 4.75): the automatic stone size is the hog line's length times this |
| `house_defaults` | `{"squash"}` | values for a house drawn from scratch (optional) |
| `rings_m` | [number] | ring radii in metres, outermost first: 12-ft, 8-ft, 4-ft, button (optional; the editor draws them) |
| `others` | [string] | ids of other calibrated videos, for *Copy from…* |
| `shots` | integer or null | as in Video |
| `job` | Job or null | as in Video |

It must also answer for an id in `others` whose video files are not on the backend: *Copy
from…* reads `calib` from it.

### Calibration

```json
{
 "video": "proxy_03",
 "proxy_size": [640, 360],
 "notes": "free text",
 "segments": [
  {"start_s": 0, "end_s": 9391, "note": "...",
   "gates": [
    {"id": "S1", "sheet": "S1", "end": "A",
     "hog": [[12.5, 198], [318, 205]], "toward": [160, 240],
     "back_px": 8, "fwd_px": 25, "squash": 0.55, "stone_px": 14}
   ],
   "houses": [
    {"id": "R-S1-B", "sheet": "S1", "end": "B", "panel": "R",
     "tee": [378, 222.4], "pts": [[337, 254], [415.1, 193.7], [452, 229], [308, 216]], "squash": 0.55}
   ]}
 ]
}
```

A *gate* is one sheet the camera watches:

| key | meaning |
|---|---|
| `id`, `sheet` | unique id and the label shown to people (1–16 letters, digits, spaces, `-`, `_`) |
| `end` | `A` or `B`, which end of the sheet this is (kept as given) |
| `hog` | the two ends of the hog line in front of the house, on the sheet's edges |
| `toward` | a point down the sheet from the hog line's middle: the direction a delivered stone travels |
| `back_px`, `fwd_px` | how far the detection band reaches before and after the hog line, in pixels |
| `squash` | a stone's height / width in the picture (perspective) |
| `stone_px` | stone diameter in pixels; left out: automatic (see `stone_per_sheet_width`) |

The editor draws each gate's band as the quadrilateral `p1 − back·u`, `p2 − back·u`,
`p2 + fwd·u`, `p1 + fwd·u`, where `p1`, `p2` are the `hog` points and `u` is the unit
vector from the hog line's middle to `toward`. The engine should look for stones in that
band.

A *house* (optional; without one, stone positions are not read) is the house of one sheet at
one end, as one camera panel shows it:

| key | meaning |
|---|---|
| `id` | unique within the segment (the editor makes `<panel>-<sheet>-<end>`) |
| `sheet`, `end` | the gate's sheet label, and which end of the sheet the house is at: a stone delivered from the other end finishes here |
| `panel` | `L` or `R`: the half of the frame (x < 320 or not) that shows it; detection never crops into the other half |
| `tee` | the tee |
| `pts` | four points on the outer (12-ft, radius 1.829 m) ring: where it meets the centre line behind the tee (*back*, away from the hog line) and in front of it (*front*), and where it meets the tee line on the thrower's *left* and *right* (as seen by someone delivering into this house) |
| `squash`, `sheet_w_m` | a stone's height / width in the picture; the sheet width in metres (default 4.75) |

The five points fix a homography from proxy pixels to metres on the ice: x across the sheet
(+ = thrower's right), y along it (+ = toward the back line), origin at the tee. A backend
must refuse points that do not fit a flat ring (this one: more than 3 px off), with a message.
Points may lie up to 40 px outside the frame (a ring cut by the picture's edge).

Segments are camera positions over time, in order, each starting where the previous one ends
(the first at 0). The editor shows one segment at a time and can split one at a chosen time,
copying its gates and houses.

### `POST /api/calib?v=<id>` — SaveResult

Body, one camera segment: `{"gates": [gate, ...], "houses": [house, ...], "notes": "..."}`
(the editor sends every key above except that `stone_px` is left out when automatic). These
replace the first segment's gates and houses and keep the other segments; without `houses`
the saved houses are kept, `[]` removes them. Several segments:
`{"segments": [{"start_s", "end_s", "note", "gates", "houses"}], "notes": "..."}` replaces
them all (the last one is stretched to the end of the video). Answer: `{"changed": bool,
"path": string}` (the GUI shows "Saved <path>" or "No changes"). This backend also returns
the stored `calib`, each gate's band polygon and each house's fitted rings
(`houses: [{segment, id, err_px, rings}]`). Invalid input: 400 with a message naming the
sheet (or segment, or house) and the problem.

### `POST /api/process?v=<id>` and `GET /api/job?v=<id>` — Job

`process` queues the detection of a saved calibration (409 if there is none) and returns
the job. This backend's steps are `proxy`, `detect` (motion at the hog lines), `verify` (the
stone detector confirms or rejects each delivery), `positions` (where the stones stop) and
`summary`; `verify` and `positions` never fail a job: without the stone model or houses they
finish with a `note` saying they were skipped. The editor then the editor then asks for `job` once a second until `state` is `done` or `error`,
and opens the gamesheets (then the player) when it is `done`. If the calibration is saved again while a job runs,
the backend should run it again afterwards (`rerun`), so the results match what was saved.

| field | type | meaning |
|---|---|---|
| `state` | `queued`, `running`, `done`, `error` | (`none` from `job` when there is no job) |
| `full` | boolean | true: detection; false: only preparing the video after its upload |
| `steps` | [{`name`, `label`, `state`, `progress`, `note`?}] | shown as a checklist; `state` is `pending`, `running`, `done` or `error`, `progress` 0–1 |
| `queue_position` | integer or null | 1 = next |
| `rerun` | boolean | will run again with a newer calibration |
| `result` | `{"shots": integer}` or null | when `done` |
| `error`, `log` | string, [string] | shown when `state` is `error` |

### `GET /api/shots?v=<id>` — Shots, and `GET /api/shots`

`{"id", "duration_s", "shots": [Shot]}` for one video (404 if it has no results), or
`{"videos": [Shots]}` for every video that has results. `duration_s` is the length the
detector saw (null: unknown; the player then fits the timeline to the shots).

| Shot field | type | meaning |
|---|---|---|
| `shot_idx` | integer | number of the delivery, from 0, in time order |
| `time_s` | number | the estimated moment of release: the hog-line crossing plus an offset measured on hand-timed videos, about −0.5 s for `out` and about −11 s for `in` |
| `confidence` | number, 0–1 | after the stone check when there was one |
| `sheet` | string | the gate's `sheet` label |
| `direction` | `out` or `in` | `out`: delivered from the end the camera watches; `in`: delivered from the far end, seen arriving |
| `t_cross` | number, optional | when the stone crosses the gate, i.e. is visible in the frame; the editor's shot buttons jump there (`time_s` if left out) |
| `t_release` | number, optional | same as `time_s`, when the stone check ran |
| `conf_motion` | number, optional | the confidence from motion alone |
| `stone_score` | number 0–1, optional | how clearly the stone detector saw one stone slide through the hog line the right way |

### `GET /api/positions?v=<id>` — Positions

Where the stones came to rest after each shot (404 until the `positions` step has run once).
Positions are metres from the tee of the house the shot finished in, x across (+ = thrower's
right), y along the sheet (+ = toward the back line).

```json
{"video": "proxy_01_2",
 "houses": [{"segment": 0, "id": "R-S1-B", "sheet": "S1", "end": "B", "panel": "R", "start_s": 0, "end_s": 7623, "err_px": 0.1, "rings_m": [1.829, 1.219, 0.61, 0.152]}],
 "shots": [{"shot_idx": 3, "sheet": "S1", "direction": "out", "t_cross": 155.5, "t_release": 155.0,
            "house": "R-S1-B", "end": "B", "status": "settled", "t_settle": 171.0, "samples": 5,
            "stones": [{"x_m": 0.12, "y_m": -0.4, "r_m": 0.42, "in_house": true, "conf": 0.9, "px": [540.1, 255.3]}]}],
 "ends": [{"sheet": "S1", "end_no": 1, "delivered_from": "A", "house_end": "B", "start_s": 100, "end_s": 890,
           "shots": [0, 3, 5], "final": 5, "status": "settled", "stones": [...]}]}
```

`status`: `settled` (the layout stayed the same for three samples a second apart),
`unsettled` (it never did, e.g. people in the house: the steadiest layout seen is given),
`no_house` (no house calibrated for that sheet and end) or `no_model` (no stone detector).
`stones` is sorted by distance from the tee; only stones within 2.5 m of the tee are read.

Optional, for the gamesheets (`sheets.html`), which draw what is there and skip what is not:

| field | type | meaning |
|---|---|---|
| `sheet_stones` | [stone] | every stone in play after the shot, guards included (same fields as `stones`); drawn instead of `stones` when present |
| `paths` | [{`kind`, `colour`, `points`}] | observed paths: `kind` `delivered` (the shot's stone) or `moved` (a stone it moved); `points` [[t, x_m, y_m]] in the house's frame, `[t, null, null]` where it was not seen |
| stone `colour` | `red`, `yellow` or null | handle colour |
| stone `change` | string | `delivered`, `moved`, `unchanged`, …: the stone marked as new is the `delivered` one (without it, the page compares with the previous shot into that house) |

### `GET /api/video?v=<id>&kind=proxy|source`

The video file for the player's `<video>` element. It must answer `Range` requests (206) so
the player can seek, and `HEAD` (the player uses it to tell a missing file from an
undecodable one). `proxy` should be an H.264 MP4, which every browser plays; `source` is
the original as uploaded. 404 if that file is not there.
