# Curling shot detector: GUI

The web interface of the curling shot detector. You drop a video, mark the hog lines on a
frame, and the gamesheets open: one drawing per delivery the backend found, which opens the
shot player at that delivery. A multi-camera (broadcast) video skips all that and opens
straight in the player with its shots preloaded.

It has no detection code. It talks to a backend over the HTTP API described in
[API.md](API.md), so it can sit in front of any engine that serves that API. The detector
that does is
[csi4900-curling/curling-motion-trail-detector-api](https://github.com/csi4900-curling/curling-motion-trail-detector-api).

## Run (Docker)

```bash
docker compose up -d --build
```

Then start the backend, in a clone of the backend repository: `docker compose up -d --build`
there, before or after this one. Open <http://localhost:8000/>. With both running:

1. **Drop a video** (MP4, MOV, M4V, MKV, AVI or WebM) and say how it was filmed: *Static
   camera* or *Multi-camera* ([below](#multi-camera-videos)). It is uploaded to the backend, which
   starts preparing it. A file that is already there is offered to *Open* instead.
   *Cancel upload*, under the progress bar, stops an upload (a wrong file); nothing is kept.
2. **Calibrate.** The editor opens by itself. For each sheet the camera sees, click the two
   ends of the hog line, drag the green arrow down the sheet, and check the stone size.
   *How to calibrate*, at the top of the left panel (click to open it), walks through it.
3. **Save & run detection.** The page shows the backend's progress, then opens the gamesheets.

The home page shows every video on the backend as a card: a frame of the video, its state
(*Ready*, *Needs calibration*, *Detecting · 62%*, …) and one button for the next step (*View
shots*, or *Calibrate*); its *⋯* menu has *Calibrate*, *Shots*, *Use as multi-camera / static
camera* and *Delete video…*. Deleting asks first, then takes the video off the list with its
calibration and shots; the backend moves the files to its `data/trash/` folder rather than erasing
them (put them back to restore the video). It is refused while the video is being processed. The chips above
filter the cards, and the search box finds a video by name.

Every page has the same top bar: the logo and name lead back to the home page, and on a
video's pages come the video's name and, in the middle, its
pages as tabs: **Calibrate** and **Shots** (once detection has run). The
pages share one layout, a card on each side of the video, so the video keeps its place and
size from one to the next; in Chrome, Edge and Safari the switch is animated. The *?*
button explains the page and lists its keys; the moon / sun button switches between light and
dark (kept in this browser; by default the system's setting). `docker compose down` stops the
GUI; `docker compose logs -f web` shows the gateway's log.

### Without a backend

The GUI starts without a backend, but every page needs one: the home page says no backend is
running and accepts no video. If the backend is started later, the pages pick it up without
restarting the GUI.

## The pages

**Calibration editor** (`calibrate.html?v=<video>`). The guide, the camera segments and the
sheets are on the left of the picture; the houses, the notes and *Save* on the right. Under
the picture come the time bar, then the background and the zoom. The frame behind the gates can be
*Clean* (a median of frames, people removed), a *Frame* at a chosen time, or a *Motion
trail* of the next 10 s. The time bar moves by 10 s or 1 min, takes a typed time, and after
a first run steps through detected shots. Scrolling (or <kbd>+</kbd> / <kbd>−</kbd>) zooms at
the pointer, *Fit* shows the whole frame; the picture itself does not move when dragged, only
the gates, houses and their handles do. Arrow keys nudge the selected handle (<kbd>Shift</kbd>:
further), <kbd>Esc</kbd> cancels; *?* lists the keys. *Copy from…* starts from another video's
calibration (filmed from the same spot). *Save* only saves; *Save & run detection* also starts
a run.

**Shots** (`sheets.html?v=<video>`): the gamesheets, where the *Shots* tab, *View shots* and a
finished run lead. Each detected shot is drawn as a sheet: the end where the stone finished, from the
hog line (bottom) to the back line (top), as the thrower sees it, with the stones left in play after
the shot (in their handle colour when the backend knows it) and the delivered stone's observed path,
plus dashed paths for the stones it moved. A blue ring marks the delivered stone (or, without that
information, a stone that is new since the previous shot into that house). *All / From A / From B*,
and a filter per sheet when there are several, keep some of the shots. Click a sheet to watch that
shot in the player; *Player* opens the player at the start. Paths, colours and guards appear only
when the backend sends them (`paths`, `colour`, `sheet_stones` in API.md); without positions, the
sheets show an empty house.

**Shot player** (`player.html?v=<video>&t=<s>`, the *Shots* tab of a gamesheet). The list of shots is on the left
of the video, the house after the selected shot on the right (empty until the video's houses
are calibrated). <kbd>←</kbd> / <kbd>→</kbd> (or the buttons right under the video) jump between shots, each jump starting *Lead-in* seconds (5)
before the shot; <kbd>Space</kbd> plays or pauses, <kbd>R</kbd> replays. On the timeline each
shot is a stone, blue from end A, orange from end B; a click jumps to the nearest one. The
list's *All / From A / From B* keeps one end's shots. *Playback* holds *Source* (the backend's
640×360 proxy, the original video, or a file chosen on this computer), *Lead-in* and *Hide
shots below* a confidence.

## Multi-camera videos

Adding a video asks how the game was filmed. *Static camera* is the flow above (calibrate, then
detect). *Multi-camera* (broadcast or edited footage that cuts between angles, which cannot be
calibrated) skips calibration and detection: the video opens straight in the player with its shots
preloaded, listed by end, without the house, the end filter or the confidence filter.

The preloaded shot times are in `web/multicam.js` (`PRELOADED_SHOTS`, by video id, or `"*"` for every
multi-camera video not listed). They hold the demo game, China v Canada at the Beijing 2022
Paralympics ([video](https://www.youtube.com/watch?v=qn9tHfcimlQ)): 125 throws in 8 ends, under
`China_Canada` and `"*"`. A video with no entry gets 128 placeholder shots (8 ends of 16 stones)
spread over its length, the same on every visit.

The camera choice is kept in this browser (localStorage), never sent to the backend, and can be
changed from a video card's menu (*Use as multi-camera / static camera*): a video's calibration and
detected shots on the backend are never touched, so switching back to static shows them again.

## Where the files go

This repository holds only the GUI's code; a session leaves nothing in it to commit.

* Uploaded videos, calibrations and detection results are stored by the backend, in its own
  folder (it keeps them out of git too).
* The camera type of each video (static or multi-camera) is kept in the browser.
* `.gitignore` leaves out `.env`, `node_modules/`, and video and CSV files saved anywhere in
  the working copy (test clips, CSV downloads). `.dockerignore`
  keeps them out of the image's build context.

## How it reaches the backend

```
browser ──> GUI (nginx, port 8000)
              ├─ /           the pages in web/
              └─ /api/...  ──> backend (CSD_BACKEND_URL)
```

The browser only sees the GUI. nginx serves the pages and forwards every `/api/` request
to the backend unchanged (`gateway/default.conf.template`), with no size limit on uploads.
By default the backend is `csd-backend` on the Docker network `csd`: the name the backend's
compose file gives its API. Both compose files declare that network, so either can start
first and creates it; the second prints a warning that the network already exists, which
is expected. nginx resolves the backend's name while it runs, not only at start, so the
backend may start, stop or restart at any time. While none answers, `/api/` returns 503
with `{"error": "no backend is running at ...", "no_backend": true}`, and the pages say so.

For a backend somewhere else, set `CSD_BACKEND_URL`, e.g. `http://192.168.1.20:8001` (the
backend must then be published on `0.0.0.0`).

## Settings

All optional. Put them in a `.env` file next to `docker-compose.yml`; `.env.example` lists
them.

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8000 | port of the GUI on this machine |
| `CSD_HOST` | 127.0.0.1 | address the GUI is published on; `0.0.0.0` makes it reachable from other machines (there is no login) |
| `CSD_BACKEND_URL` | `http://csd-backend:8001` | the backend API, as `scheme://host:port` (no path) |
| `CSD_NETWORK` | `csd` | Docker network shared with the backend |

The backend refuses requests addressed to host names it does not know (protection against
DNS rebinding); localhost and IP addresses always work. To open the GUI as, say,
`http://coach-laptop.local:8000/`, add `coach-laptop.local` to the backend's
`CSD_ALLOWED_HOSTS`.

## Code

```
web/index.html          home page: drop a video (static or multi-camera), cards of the videos and their state
web/calibrate.html      calibration editor (SVG over a frame of the video), runs detection
web/sheets.html         gamesheets: one drawing per shot (stones and path), each opening the player
web/player.html         shot player: video, shot list, timeline, ←/→
web/app.css             shared look of every page: light and dark colours, top bar, popovers
web/ui.js               shared behaviour: the light/dark button, the "?" and other popovers
web/multicam.js         multi-camera videos: the camera type kept per video, the preloaded shot times
web/favicon.svg         the logo (a house) in the browser tab
web/facades/backend.js  the facade: every call to the backend goes through it
gateway/                nginx: serves web/, forwards /api/ to the backend (checks CSD_BACKEND_URL at start)
API.md                  the HTTP API the facade expects
tests/e2e.cjs           browser tests through the gateway to a running backend
Dockerfile, docker-compose.yml, .env.example
```

The pages are plain HTML and JavaScript, with no build step and no libraries. They never
build a backend URL themselves; they call `Backend.*` in `web/facades/backend.js`. To use
another engine, give it the API in [API.md](API.md), or change the facade's functions to
call the engine's own API and return the same shapes.

## Tests

`tests/e2e.cjs` drives the real pages in Chromium with Playwright, against a running GUI
and backend. It needs Node.js and Playwright; install Playwright outside the repository and
point `NODE_PATH` at it:

```bash
mkdir -p ~/csd-e2e && (cd ~/csd-e2e && npm install playwright && npx playwright install chromium)
export NODE_PATH=~/csd-e2e/node_modules
node tests/e2e.cjs http://localhost:8000 run proxy_03
node tests/e2e.cjs http://localhost:8000 unchanged
node tests/e2e.cjs http://localhost:8000 redraw proxy_03 --run
node tests/e2e.cjs http://localhost:8000 upload clip.mp4 proxy_03
```

It prints one JSON line per check and exits with 1 if any failed.

* `run VIDEO` runs detection on a video that is already calibrated and waits for the player.
* `unchanged [VIDEO..]` saves each video's calibration without changes (default: `proxy_01`
  to `proxy_05`); nothing may change.
* `redraw VIDEO [--run]` deletes every sheet, draws it again with the mouse and saves
  (`--run`: and runs detection).
* `upload FILE COPY_FROM` uploads a file, copies another video's calibration, and runs it.

These flows use the backend's training videos, calibrated and with results: see the
backend's README (*The training videos*). `run`, `redraw` and `upload` change calibrations
and results on the backend; to undo that, copy its `reference/calib` and `reference/shots`
into place again there. `upload` leaves the uploaded video on the backend
(`data/videos/uploads/`). Test clips saved here are ignored by git.

Playwright's own Chromium cannot play H.264, so the tests check the shot list, not the
picture.

## References

This GUI wraps the work of two other repositories of the project:

* [csi4900-curling/llm-video-processing](https://github.com/csi4900-curling/llm-video-processing):
  the multi-camera pipeline, which finds the throws in broadcast footage. The throw times
  preloaded for multi-camera videos (`web/multicam.js`) come from it.
* [csi4900-curling/gamestate-explorations](https://github.com/csi4900-curling/gamestate-explorations):
  the fixed-camera pipeline (calibration, stone detection, shots and positions). The backend
  that serves this GUI (`curling-cv-detector-api`) runs a copy of it.
