# Curling shot detector: GUI (apps/gui)

> Part of the mono-repo: see the [root README](../../README.md) and
> [docs/ONBOARDING.md](../../docs/ONBOARDING.md). The services' contract is
> [MODES_API.md](MODES_API.md). Commands below run from the repository root.

The web interface of the curling shot detector. You drop a video and say how the game was
filmed:

* **Static camera**: fixed cameras over the sheets (a left/right split screen of two fixed
  cameras). The video goes to the static camera service (`services/gamestate`). You align a
  rink template on each camera, then the analysis follows every stone and reads the board
  after each throw. The throws open on the **gamesheets**, one drawing per throw, and in the
  **player**.
* **Multi-camera**: broadcast or edited footage that cuts between angles. The video goes to
  the multi-camera service (`services/llm-video`), and the analysis starts right away, with no
  calibration: the footage is cut into clips at the camera cuts and a vision model judges
  whether each clip shows a throw. The video opens straight in the **player**.

The GUI has no analysis code: the pages call the two services through `web/facades/` over the
HTTP API in [MODES_API.md](MODES_API.md), plus each service's extras
(`services/gamestate/API.md`, `services/llm-video/API.md`).

## Run

```bash
scripts/dev.sh --fake               # no Docker, made-up pipelines: the quickest way to try every page
docker compose up -d --build        # or with Docker (CSD_SINGLE_FAKE=1 / CSD_MULTI_FAKE=1 in .env for a demo)
```

Open <http://localhost:8000/>. Real analyses need the models and environments described in
each service's `SERVICE.md`.

1. **Drop a video** (MP4, MOV, M4V, MKV, AVI or WebM), or click *Choose a video*.
2. **Say how it was filmed**: *Static camera* or *Multi-camera*. A service that is not running
   cannot be chosen. A file that is already on that service is offered to *Open* instead.
   *Cancel upload*, under the progress bar, stops an upload; nothing is kept.
3. **Static camera**: the calibration page opens. Load a frame where the sheets are clearly
   visible, drag the rink template onto the ice of the left camera, then the right one, check
   both cameras, confirm and save. Then *Analyse* (team names are optional). When it is done,
   the gamesheets open.
   **Multi-camera**: the analysis starts with the settings last used, and the player opens and
   shows its progress. If it cannot start (the vision model's endpoint does not answer, a key is
   missing, another analysis is running), the player says why: fix the settings under
   *Analysis* and press *Analyse*.

The home page shows every video of both services as a card: its camera, its state (*Ready*,
*Needs calibration*, *Not analysed*, *Ask the vision model · 62%*, …) and one button for the
next step (*View throws*, *Calibrate*, *Analyse*). Its *⋯* menu opens its pages and has
*Delete video…*, which asks first, then has the service move the video and everything made
from it into its trash folder (nothing is erased; a static video's calibration stays, for the
same recording uploaded again). The chips filter the cards, the search box finds a video by
name. The two dots in the top bar say whether each service answers.

**Only one analysis runs at a time**, across both services: while one is queued or running,
*Analyse* waits on the other service's videos, and says which video holds it
(`web/facades/modes.js`).

Every page has the same top bar: the logo leads back to the home page, and on a video's pages
come the video's name, its camera, and its pages as tabs: **Calibrate** (static camera only) and
**Shots** (a static video's gamesheets, a multi-camera video's player). The *?* button explains
the page and lists its keys; the moon / sun button switches between light and dark.

## The pages

A video's pages take `?v=<video id>&cam=static|multi`: the two services keep separate lists,
so the same id can exist on both.

**Calibrate** (`calibrate.html?v=<id>&cam=static`): the rink-template editor on the left, the
saved calibrations and the analysis on the right. *Load frame* extracts the exact source
frame at the typed time; the canvas shows one camera (half of the frame) with the template.
Yellow centre: move · white handles: size · pink diamonds: perspective · round handle: rotate ·
far diamond: hog line (fitted by the service, the house stays put); arrow keys nudge the
selected handle. *Check both cameras* asks the service's fitter; look at the projected cyan
lines, tick the box, write your name and *Save calibration* (each save is a new record).
*Analyse* runs the five stages (stones, colours, trajectories, boards, ends and score) on the
calibrated interval; the steps show while it runs, and the page moves on to the gamesheets.

**Gamesheets** (`sheets.html?v=<id>&cam=static`): one drawing per throw, grouped by end with
the end's score: the receiving end of the sheet from the hog line (bottom) to the back line
(top), as the thrower sees it, with the delivered stone's path (blue), the stones it moved
(dashed, and dashed rings where they were), and the stones after the throw in their handle
colour. The pills keep one team's throws. A click opens the player at that throw.

**Player** (`player.html?v=<id>&cam=static|multi&t=<s>`): the throws are on the left of the
video, the selected throw on the right. <kbd>←</kbd> / <kbd>→</kbd> (or the buttons under the
video) jump between throws, each jump starting *Lead-in* seconds (5) early; <kbd>Space</kbd>
plays or pauses, <kbd>R</kbd> replays. On the timeline each throw is a stone; a click jumps to
the nearest one. *Playback* holds the source (the service's video, or a file on this computer,
for a video the browser cannot play) and the lead-in.

* Static camera: throws listed by end, coloured by the stone's handle; on the right the board
  after the throw, the points lying, the speed and the curl, *Jump to settle* and *Hog line*.
* Multi-camera: the throws the vision model found (*other clips* lists the rest too); on the
  right the contact sheet the model judged, its verdict, confidence and reason, and *A throw* /
  *Not a throw* to correct it (saved with the run; *Back to the model's verdict* undoes it).
  *Analysis*, under the video, holds the model settings (backend, endpoint, model, input,
  requests at once, an API key for one run only) with *Analyse* and *Cancel*. While an analysis
  runs, the right card shows its steps.

## Where the files go

The GUI keeps no data of its own. Uploaded videos, calibrations and results are kept by the
services in their own folders, which git ignores (`services/gamestate/workbench-data/`,
`services/llm-video/media/` and `runs/` by default); deleted videos go to their trash folders
there (`trash/` and `media/.trash/`).

## How it reaches the services

```
browser ──> GUI (nginx, port 8000)
              ├─ /              the pages in web/
              ├─ /api/single/ ──> static camera service (CSD_SINGLE_URL), prefix stripped
              ├─ /api/multi/  ──> multi-camera service (CSD_MULTI_URL), prefix stripped
              └─ /api/...     ──> fixed-camera detector (CSD_BACKEND_URL), unchanged; no page uses it
```

The browser only sees the GUI. nginx serves the pages and forwards the API requests
(`gateway/default.conf.template`), with no size limit on uploads. It resolves the services'
names while it runs, so a service may start, stop or restart at any time; while one does not
answer, its prefix returns 503 with `{"error": "...", "no_backend": true}` and the pages say so.

## Settings

All optional. Put them in a `.env` file next to the root `docker-compose.yml`; `.env.example`
lists them all (each service adds its own).

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8000 | port of the GUI on this machine |
| `CSD_HOST` | 127.0.0.1 | address the GUI is published on; `0.0.0.0` makes it reachable from other machines (there is no login) |
| `CSD_SINGLE_URL` | `http://csd-single:8102` | the static camera service, as `scheme://host:port` (no path) |
| `CSD_MULTI_URL` | `http://csd-multi:8103` | the multi-camera service |
| `CSD_BACKEND_URL` | `http://csd-backend:8001` | the fixed-camera detector (no page uses it) |
| `CSD_NETWORK` | `csd` | Docker network shared with the services |

## Code

```
web/index.html          home page: drop a video, the camera question, cards of both services' videos, delete
web/calibrate.html      static camera: rink-template calibration and the analysis
web/sheets.html         static camera: the gamesheets, one drawing per throw, by end
web/player.html         the player of both cameras: video, throws, timeline, ←/→, the selected throw
web/single/calibration.js  the rink-template editor (from the workbench's calibration editor)
web/cams.js             which camera a video is and which service it is on (?cam=static|multi)
web/app.css             shared look of every page: light and dark colours, top bar, popovers
web/ui.js               shared behaviour: the light/dark button, popovers, a video's tabs
web/favicon.svg         the logo (a house) in the browser tab
web/facades/single.js   every call to the static camera service (services/gamestate)
web/facades/multi.js    every call to the multi-camera service (services/llm-video)
web/facades/modes.js    one analysis at a time across both services
web/facades/backend.js  the fixed-camera detector's facade (API.md); no page loads it any more
gateway/                nginx: serves web/, forwards the API prefixes
MODES_API.md            the HTTP API the two camera services answer
API.md                  the fixed-camera detector's API
tests/e2e.cjs           browser tests through the gateway to the services
Dockerfile              the gateway image (docker-compose.yml and .env.example are at the repository root)
```

The pages are plain HTML and JavaScript, with no build step and no libraries. They never
build a service URL themselves; they call `Single.*` and `Multi.*` in `web/facades/`.

## Tests

`apps/gui/tests/e2e.cjs` drives the real pages in Chromium with Playwright, against
`scripts/dev.sh --fake` (both services with made-up pipelines). It needs Node.js and
Playwright; install Playwright outside the repository and point `NODE_PATH` at it:

```bash
mkdir -p ~/csd-e2e && (cd ~/csd-e2e && npm install playwright && npx playwright install chromium)
export NODE_PATH=~/csd-e2e/node_modules
scripts/dev.sh --fake &
node apps/gui/tests/e2e.cjs http://127.0.0.1:8000 static clip.mp4
node apps/gui/tests/e2e.cjs http://127.0.0.1:8000 multi clip.mp4
```

It prints one JSON line per check and exits with 1 if any failed.

* `static FILE` drops `FILE` on the home page as a static camera video, calibrates it on the
  calibration page (the fake fitter accepts the default template), analyses it, checks the
  gamesheets, opens a throw in the player, and deletes the video.
* `multi FILE` drops `FILE` as a multi-camera video, waits in the player for the analysis,
  corrects a verdict and restores it, and deletes the video.

`FILE` is any short video, e.g. `ffmpeg -f lavfi -i testsrc=size=640x360:rate=25 -t 30 -pix_fmt yuv420p clip.mp4`.
Both flows leave nothing behind but the services' trash folders.
