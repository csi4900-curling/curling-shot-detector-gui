# Static camera service: API

The service in `api/` answers the GUI's camera-mode API for mode `single` (the GUI's *static camera* videos)
([apps/gui/MODES_API.md](../../apps/gui/MODES_API.md)): `health`, `videos`, `upload`,
`analyze`, `job`, `cancel`, `delete`, `results`, `video`. The gateway forwards `/api/single/<path>` here
as `/<path>`; a request that still carries `/api/single` is accepted too. Every POST needs
`X-CSD: 1` (403 otherwise). Errors are `{"error": "..."}` with 400 (bad request), 403, 404
(unknown video or nothing yet), 409 (not calibrated), 411/413 (upload without length or too
large), 415 (not a readable video) or 503 (something the step needs is not installed).

This page lists what this service adds or specifies. How it maps onto the workbench:
[SERVICE.md](SERVICE.md).

## Core endpoints: what this service puts in them

* **`health`**: `ready` is false while the profile's pipeline assets are missing (detector
  Python environment, YOLO weights and OpenVINO export, OpenCLIP packages and cache, OpenCL
  runtime paths, OCR models, person segmenter) or the service's own Python lacks OpenCV,
  NumPy or SciPy (calibration fitter); `problems` says which file or package. Extra fields:
  `fake`, `calibration` (`full`, `fake` or `unavailable`), `profile`.
* **`upload?name=`**: raw body with `Content-Length`, streamed to `<data>/uploads/`, then read
  with OpenCV or, without it, ffprobe. Answer `{"id", "name", "size", "duration_s"}`. Limit:
  the profile's `max_upload_bytes` (8 GiB).
* **`videos`**: Video `status` is `uploaded`, `calibrated`, `analysing`, `analysed`, `failed`
  or `recording missing`; extra fields `calibrated`, `fps`, `size_px`. `job` is the video's
  latest job (also from before the service started).
* **`analyze?v=`** (202): options, all optional:
  `{"start_s", "end_s", "teams": ["<red team>", "<yellow team>"], "calibration_ids": [...]}`.
  The interval defaults to the latest confirmed calibration's interval. 409 when no confirmed
  calibration covers it; 503 when `health.ready` is false. While a job runs, `analyze`
  answers that job.
* **Job**: `steps` are the workbench's five stages, `observations`, `stone_colours`,
  `trajectories`, `boards`, `report`; `state` is `pending`, `running`, `done` or `error`.
  Progress inside a stage is known for `observations` only (from the detector's progress
  files). Job `state` adds `cancelled`. Extra fields: `message`, `job_id` (the workbench's
  job), `created_at`, `interval_s`, `fake`. `log`: the last 30 lines of the current stage's log.
* **`delete?v=`**: moves the GUI's row, the workbench's video record, the uploaded recording and
  its playback copy (when they are in the data directory and no other video uses them) and the
  video's analyses into `<data>/trash/<v>-<time>/`, under the paths they had. Confirmed
  calibrations stay: they belong to the recording's content, so the same recording uploaded
  again is calibrated already. 409 while an analysis of it is queued or running.
* **Results**: one event per detected throw (`kind: "throw"`), in time order. `time_s` is
  2 s before the stone's hog-line crossing or arrival, so the player shows the delivery;
  `end_s` the end of the settled-board window. `confidence` is always null: the pipeline
  reports no calibrated probability. `label`: `Throw n · <colour> (<team>)`, with
  `· board unresolved` when no before/after board was proposed. `detail`:

  | key | meaning |
  |---|---|
  | `event_id`, `status`, `reason` | the workbench's candidate id; `review_proposal` or `unresolved` (and why) |
  | `crossing_time_s`, `arrival_time_s`, `settle_interval_s` | hog-line crossing, arrival at the receiving end, quiet-board window |
  | `panel`, `hog_y_m`, `dimensions` | which camera half; rink coordinates in metres, tee at (0, 0), hog line at `y = hog_y_m` (±6.401) |
  | `delivered` | `{tracker_id, colour, team}` |
  | `paths` | `[{id, delivered, points: [[t, x, y], ...], gaps}]`, observed positions of the moving stones (at most 160 points each) |
  | `before`, `after` | stones in play `[{id, x, y, colour, change?}]` before the throw and on the settled board |
  | `changes` | counts: delivered, moved, unchanged, left_view_or_lost, appeared_unexplained |
  | `points_lying`, `points_status` | `{team: points}` on the board after the throw, conditional on these observations |
  | `end_index`, `throw_in_end`, `direction`, `rock_pair`, `kinematics` | inferred end context; `kinematics.receiving_mean_speed_m_s`, `lateral_curl_m` |
  | `limitations` | the pipeline's own caveats for this throw |

  `summary`: `job_id`, `interval_s`, `fake`, `teams`, `group_to_team`, `ends`
  (`[{end_index, direction, throws, event_ids, end_score, running_total, score_status}]`),
  `final_total`, `score_status`, `detected_throws`, `post_throw_proposals`, `unresolved`,
  `trajectory_status`, `calibration_status`, `message`, `scope`. Scores are provisional
  board readings, not official totals. `links`: the workbench's own result pages and JSON
  files, under `result-files/<v>/`.

## Calibration endpoints

The broadcast is a left/right split screen; each half is a camera. A calibration aligns a
regulation rink template (a pinhole camera: `template_parameters` = `camera_x_m`,
`distance_m`, `height_m`, `focal_px`, `yaw_deg`, `pitch_deg`, `roll_deg`) on each half, is
checked by the workbench's fitter (`prototype/rink_template.py`, image-registration support)
and confirmed by a named operator. Records are the workbench's own (`<data>/calibrations/`).

| method and path | answer |
|---|---|
| `GET calib?v=` | `{id, duration_s, fps, size_px, layout, panels: ["left","right"], can_check, method, problems, calibrations: [record], usable: [id]}`; `usable`: confirmed records an analysis can use |
| `POST calib/frame?v=` `{"time_s"}` (201) | the exact source frame: `{id, time_s, frame_index, size_px, image_url, image_sha256}` |
| `GET calib/frame-image?v=&id=` | that frame as PNG (whole frame, both cameras) |
| `POST calib/preview?v=` `{"valid_interval_s": [a, b], "panels": {"left": {"frame_id", "template_parameters"}, "right": {...}}}` | preview record `{id, status: checks_passed\|rejected, panels: {left: {status, reasons, overlay_lines_normalized, ...}}}` (`valid_interval_s` defaults to the whole video) |
| `POST calib/confirm?v=` `{"preview_id", "confirmed": true, "reviewer", "operator_kind": "human"\|"agent"}` (201) | the confirmed record |
| `POST calib/hog-edit` `{"parameters", "panel", "target_native_px", "maximum_house_drift_px", "house_parameters"}` | `{parameters, target_reached, ...}`: moves the template's hog line while keeping the house in place (`rink_template.edit_hog_handle`) |
| `GET calib/template.js` | the workbench's `calibration_template.js` (`window.CalibrationTemplate`), so the page draws the camera model the fitter uses |
| `GET result-files/<v>/<path>` | a file of the video's latest finished result (the workbench's pages, with their video source pointed at `video?v=`) |

Without OpenCV, NumPy and SciPy in the service's Python, frames still load (ffmpeg) but
`preview`, `confirm` and `hog-edit` answer 503. In fake mode, previews accept any finite
template, check nothing and say so (`check_status`); records are marked `fake`.

## Settings

| flag | environment | default |
|---|---|---|
| `--port` | `CSD_PORT_SINGLE` | 8102 |
| `--host` | `CSD_HOST_BIND` | 127.0.0.1 (the container uses 0.0.0.0) |
| `--data` | `CSD_DATA_DIR` | `services/gamestate/workbench-data/` |
| `--profile` | `CSD_GAMESTATE_PROFILE` | `prototype/config/workbench.json` |
| `--fake` | `CSD_FAKE_PIPELINE=1` | off |
| `--fake-stage-seconds` | `CSD_FAKE_STAGE_S` | 1.5 |
| `--web` | `CSD_WEB_DIR` | none: also serve the GUI's `web/` at `/` (development) |
| | `CSD_QUIET=1` | no request log |

Only one server may own a data directory at a time (the workbench's lock file); the
workbench's own UI (`./curling-workbench --data <dir>`) can open the same directory when this
service is stopped.
