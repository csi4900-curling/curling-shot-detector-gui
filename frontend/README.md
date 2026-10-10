# Curling Shot Detector: frontend

The GUI of the curling shot detector. You drop a video, mark the hog lines on a frame, and
a shot player opens with every delivery the backend found. In *Labelling* mode you go
through a video yourself, confirm each shot, and export the list as a CSV. It has no
detection code: it talks to a backend over the HTTP API in [API.md](API.md), so it can sit
in front of any engine that serves that API.

## Run (Docker)

The backend must be running first (its own folder or repository: `docker compose up -d`
there). Then:

```bash
docker compose up -d --build
```

Open <http://localhost:8000/>:

1. **Drop a video** (MP4, MOV, M4V, MKV, AVI or WebM). It is uploaded to the backend, which
   starts preparing it.
2. **Calibrate.** The editor opens by itself. For each sheet the camera sees, click the two
   ends of the hog line, drag the green arrow down the sheet, and check the stone size. The
   *How to calibrate* box on the page walks through it.
3. **Save & run detection.** The page shows the backend's progress, then opens the shot
   player. ← / → jump between deliveries; each jump starts 5 s before the shot.

`docker compose down` stops it.

## Labelling

Switch the home page to **Labelling** (or open `index.html?mode=label`) and drop a video:
the labelling page opens on it instead of the editor. Every video in the list also has a
*Label* button, and the player has a *Label* link.

* Play the video and press **Confirm shot** (or <kbd>Enter</kbd> / <kbd>C</kbd>) when a stone
  crosses the hog line, the moment the detector's times stand for. ← / → move 5 s
  (<kbd>Shift</kbd>: 1 s), <kbd>,</kbd> / <kbd>.</kbd> 0.1 s, <kbd>[</kbd> / <kbd>]</kbd> change
  the speed (up to 16×), <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes. When the calibration names
  several sheets, pick the sheet in the menu (or with keys 1–9) before confirming.
* **Suggestions.** If the video was calibrated and went through detection, its detected
  shots are listed and marked on the timeline: click one to watch it, then confirm it
  yourself or press its *✓ Confirm* to take the detected time. They are only hints;
  shots the detection missed are confirmed the same way. If the video never went through
  detection, nothing is suggested (the page links to the editor to run it, and comes back
  when it is done).
* The list is kept in this browser (localStorage), per video, as you go; nothing is sent to
  the backend. **Export CSV** downloads it as `<video>_labels.csv`; **Open CSV…** loads such
  a file back, e.g. in another browser.

The CSV has one row per confirmed shot, in time order:

| column | meaning |
|---|---|
| `video` | video id |
| `shot_idx` | number of the shot, from 0 |
| `time_s`, `time` | when it was confirmed, in seconds and as h:mm:ss.ss from the start of the video |
| `sheet` | the sheet chosen, or the suggestion's sheet; empty if not given |
| `confirmed_by` | `playhead` (Confirm shot at that moment) or `suggestion` (*✓ Confirm* on a suggestion, at its detected time) |
| `detected_shot_idx`, `detected_t_cross` | the detection paired with it (its `shot_idx`, and when its stone crossed the gate); empty: not among the suggestions, or no detection |
| `note` | free text typed in the list |

A confirmed shot and a detection are paired when they are at most 5 s apart (on the same
sheet when both name one), closest pairs first. So rows with an empty `detected_shot_idx` are
shots the detection missed, and the suggestions no row points to are the detections nobody
confirmed.

## How it reaches the backend

```
browser ──> frontend (nginx, port 8000)
              ├─ /           the pages in web/
              └─ /api/...  ──> backend (CSD_BACKEND_URL)
```

The browser only sees the frontend. nginx serves the pages and forwards every `/api/`
request to the backend unchanged (`gateway/default.conf.template`). By default the backend
is the container `csd-backend` on the Docker network `csd`, which the backend's compose
file creates. The frontend's compose file joins that network, so start the backend first;
otherwise `docker compose up` stops with *network csd declared as external, but could not
be found*.

For a backend somewhere else, set `CSD_BACKEND_URL`, e.g. `http://192.168.1.20:8001`. The
network must still exist: `docker network create csd` once.

## Settings

All optional. Put them in a `.env` file next to `docker-compose.yml`; `.env.example` lists
them.

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8000 | port of the GUI on this machine |
| `CSD_HOST` | 127.0.0.1 | address the GUI is published on; `0.0.0.0` makes it reachable from other machines (there is no login) |
| `CSD_BACKEND_URL` | `http://csd-backend:8001` | the backend API, as `scheme://host:port` |
| `CSD_NETWORK` | `csd` | Docker network shared with the backend |

The backend refuses requests addressed to host names it does not know (protection against
DNS rebinding); localhost and IP addresses always work. To open the GUI as, say,
`http://coach-laptop.local:8000/`, add `coach-laptop.local` to the backend's
`CSD_ALLOWED_HOSTS`.

## Code

```
web/index.html          drop a video; list of videos and their status
web/calibrate.html      calibration editor (SVG over a frame of the video), runs detection
web/player.html         shot player: video, shot list, timeline, ←/→
web/label.html          labelling: confirm shots by hand, suggestions from detection, CSV export
web/app.css             shared look of index.html, calibrate.html and label.html
web/facades/backend.js  the facade: every call to the backend goes through it
gateway/                nginx: serves web/, forwards /api/ to the backend
API.md                  the HTTP API the facade expects
tests/e2e.cjs           browser tests through the gateway to a running backend
Dockerfile, docker-compose.yml, .env.example
```

The pages are plain HTML and JavaScript, with no build step and no libraries. They never
build a backend URL themselves; they call `Backend.*` in `web/facades/backend.js`. To use
another engine, give it the API in [API.md](API.md), or change the facade's functions to
call the engine's own API and return the same shapes.

## Tests

`tests/e2e.cjs` drives the real pages in Chromium with Playwright, against a running
frontend and backend. Install Playwright (`npm install playwright`, then
`npx playwright install chromium`) and set `NODE_PATH` to that `node_modules` folder:

```bash
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 run proxy_03
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 unchanged
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 redraw proxy_03 --run
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 upload clip.mp4 proxy_03
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 label proxy_03 proxy_03_labels.csv
NODE_PATH=/path/to/node_modules node tests/e2e.cjs http://localhost:8000 label-upload clip.webm clip_labels.csv
```

* `run VIDEO` runs detection on a video that is already calibrated and waits for the player.
* `unchanged` saves each video's calibration without changes; nothing may change.
* `redraw VIDEO` deletes every sheet and draws it again with the mouse.
* `upload FILE COPY_FROM` uploads a file, copies another video's calibration, and runs it.
* `label VIDEO [OUT.csv]` labels a video that has detections: accepts suggestions, confirms
  shots of its own, undoes, reloads, exports the CSV (and keeps a copy as `OUT.csv`), then
  loads it back. It changes nothing on the backend.
* `label-upload FILE [OUT.csv]` uploads `FILE` in Labelling mode, checks that nothing is
  suggested, confirms shots with the keyboard while it plays, and exports the CSV. `FILE`
  must be a video Playwright's Chromium plays (WebM), never run through detection.

These flows use the backend's training videos. `run`, `redraw --run` and `upload` change
results and calibrations on the backend; restore them there with git afterwards. `upload`
and `label-upload` leave the uploaded video on the backend (`data/videos/uploads/`).

Playwright's own Chromium cannot play H.264, so the tests check the shot list, not the
picture; `label-upload` plays the uploaded WebM original instead of the proxy.
