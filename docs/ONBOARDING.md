# Onboarding

Welcome. This page gets you from a fresh clone to a running app, explains how the pieces fit,
and tells you where to work for each kind of change. Read it once end to end; it takes about
fifteen minutes.

## 1. What the app is

The curling shot detector is a web app for analysing curling video, built for the CSI 4900
wheelchair-curling project. You drop a video on the home page and say how the game was filmed,
and the video goes to the service for that camera setup.

A **static camera** video (fixed cameras over the sheets, such as the left/right split-screen
broadcasts) goes to the game state service. You calibrate the rink on a frame, then the pipeline
detects throws, tracks stones, projects them onto the rink and proposes the board before and
after each throw, points lying, ends and score. The throws open on the *gamesheets*, one drawing
per throw grouped by end, and in the player. Its engine is the app-workbench from
`gamestate-explorations`, now in `services/gamestate`.

A **multi-camera** video (broadcast footage that cuts between cameras) needs no calibration: its
analysis starts as soon as it is uploaded. The service splits the video, finds stones and camera
cuts, builds one clip per camera shot with a contact sheet, and asks a vision model (a local
OpenAI-compatible server, or Gemini) whether each clip shows a live throw. The video opens in the
player. Its engine is `llm-video-processing`, now in `services/llm-video`.

A third engine, the fixed-camera CV detector copied from `curling-cv-detector-api` into
`services/detector`, is still in the repository and behind the gateway, but no page uses it
since the static camera flow moved to the game state service (with it went the old *Label*
page).

## 2. Repository layout

```
apps/gui/                  the web GUI (no build step, no libraries)
  web/                     pages: index (home), calibrate and sheets (static camera), player (both)
  web/cams.js              which camera a video is (?cam=static|multi) and so which service
  web/facades/             the only code that talks to an API: single.js, multi.js,
                           modes.js (one analysis at a time); backend.js (the detector, unused)
  web/single/              the calibration page's rink-template editor
  gateway/                 nginx config: serves web/, routes /api/... to the right engine
  MODES_API.md             contract with the two camera services (read this one)
  API.md                   contract with the fixed-camera detector
  tests/e2e.cjs            Playwright tests of both flows, against the fake pipelines
services/gamestate/        static camera engine
  prototype/               the workbench and its pipeline (as in the source repository)
  api/                     the adapter that puts the workbench behind MODES_API.md
  API.md, SERVICE.md       what the adapter adds, how it maps, what assets it needs
  docs/, scripts/          the project's own documentation and evaluation scripts
services/llm-video/        multi-camera engine
  src/                     the pipeline scripts and the PySide6 desktop app (unchanged)
  api/                     the web service in front of the pipeline
  API.md, SERVICE.md       endpoints, settings, how it maps onto the pipeline
scripts/dev.sh             run everything locally without Docker
scripts/dev_gateway.py     the nginx gateway re-done in Python, for local development
docker-compose.yml         the gateway and both services; .env.example lists every setting
```

## 3. How a request travels

The browser only ever talks to one origin, the gateway on port 8000. The gateway serves the
pages and forwards API calls by prefix:

| prefix | goes to | default address |
|---|---|---|
| `/api/single/` | static camera service, prefix stripped | `http://csd-single:8102` (`CSD_SINGLE_URL`) |
| `/api/multi/` | multi-camera service, prefix stripped | `http://csd-multi:8103` (`CSD_MULTI_URL`) |
| `/api/` | fixed-camera detector, unchanged (no page uses it) | `http://csd-backend:8001` (`CSD_BACKEND_URL`) |

When an engine does not answer, the gateway itself replies 503 with `"no_backend": true`, and
the page says that the service is not running instead of failing. Every engine can start, stop
and restart on its own; nothing has to start first.

Pages never build API URLs themselves. Each page calls a facade (`Single`, `Multi`), and the
facade calls the endpoints. Both camera services implement the same core endpoints (`health`,
`videos`, `upload`, `analyze`, `job`, `cancel`, `delete`, `results`, `video`) with the
same Job and Results shapes, described in `apps/gui/MODES_API.md`. That shared contract is what
lets the home page list both services' videos and one player show either's throws; each service lists its extras in its own
`API.md`. All POSTs carry the header `X-CSD: 1`, which the services require.

**One analysis at a time.** The two services run side by side and can both be up, but the
GUI lets only one of them analyse at a time, so two heavy pipelines never compete for the same
GPU, memory and disk. `web/facades/modes.js` asks the other service's `videos` for a queued or
running job: while there is one, the *Analyse* button is off and the page says which video
holds it (with a link), and the page checks again at the moment you press *Analyse*. A
multi-camera upload made meanwhile is not started; its player offers *Analyse* once the other
analysis is done. Within one service, one job runs at a time and the others queue. This rule
lives in the GUI only: a script calling both APIs directly, or two people pressing *Analyse* in
the same second, can still start both, and the services handle that without breaking, just
more slowly.

## 4. Getting it running

### The quickest way: fake pipelines, no Docker

You need Python 3.13 and ffmpeg. From the repository root:

```bash
scripts/dev.sh --fake
```

Open <http://127.0.0.1:8000/>. Both services run with made-up pipelines that finish in seconds
and write results in the real formats, so you can click through every page. The pages and the
health answers say that the results are fake. Without `--fake`, the same script starts the real
services, which then list in their health answer what they are missing.

### With Docker

```bash
cp .env.example .env
docker compose up -d --build
```

This builds the gateway (`web`), the static camera service (`single`, container `csd-single`)
and the multi-camera service (`multi`, container `csd-multi`) on the Docker network `csd`. For a
demo without models, set `CSD_SINGLE_FAKE=1` and `CSD_MULTI_FAKE=1` in `.env`. The fixed-camera
detector (`detector`, alias `csd-backend`, port 8001) is built from `services/detector`, whose
folder is mounted so its videos, results and models stay there; no page uses it. The
multi-camera image installs torch and ultralytics, so its first build is large and slow.

### For real analyses

The models and environments are not in git, because of their size. Each service's `SERVICE.md`
lists exactly what to provide:

* **Static camera** (`services/gamestate/SERVICE.md`): the detector's Python environment
  (`.venv-detector`), the stone detector weights and their OpenVINO export, the OpenCLIP colour
  model, OCR models and the person segmenter, at the paths in
  `prototype/config/workbench.json` (or a profile of your own, `CSD_GAMESTATE_PROFILE`). The
  default profile uses an Intel GPU through OpenVINO; a `pytorch` profile runs on the CPU. The
  service's own Python needs OpenCV, NumPy and SciPy to check and save calibrations.
* **Multi-camera** (`services/llm-video/SERVICE.md`): `uv sync` in `services/llm-video` for the
  pipeline's environment, the YOLO weights `stones_v4.pt` (`CSD_YOLO_WEIGHTS`), and a vision
  model: either a local OpenAI-compatible server (`CSD_LLM_ENDPOINT`; `src/gpu_lb.py` balances
  one over several GPUs) or a Gemini key (`GEMINI_API_KEY`, `GEMINI_PAID=1` on a paid plan).

Keys go in `.env` files, which git ignores. Never commit a key.

## 5. How each camera setup flows

The home page (`index.html`) lists both services' videos as cards, with each one's camera and
state, and asks, for every video dropped on it: *Static camera* or *Multi-camera*? The answer
picks the service it is uploaded to. A card's menu deletes a video: the service moves it and what
was made from it into its trash folder (`delete`). A video's pages take `?v=<id>&cam=static|multi`.

### Static camera (`calibrate.html`, `sheets.html`, `player.html` → `services/gamestate`)

1. The page asks `health` and shows any problem (missing weights, no calibration fitter).
2. You drop a recording and choose *Static camera*. It is streamed to `upload`, registered by
   the workbench, and the calibration page opens.
3. You calibrate: load a frame (`calib/frame`), drag the rink template onto the left camera
   half and then the right, look at the projected overlay (`calib/preview`), name the operator
   and confirm (`calib/confirm`). Without a confirmed calibration, `analyze` answers 409.
4. *Analyse* calls `analyze`; the workbench snapshots the code, configuration and calibration
   into a job and runs its five stages (observations, stone colours, trajectories, boards,
   report). The page polls `job` every second, shows the stages as a checklist, and opens the
   gamesheets when it is done.
5. The gamesheets draw each throw's receiving end with the stone paths and the board after it,
   grouped by end with the end's score; a click opens the player at that throw. The player
   plays the video with each throw on a timeline (← and → jump between throws) and shows the
   board after the selected throw, the points lying, speed and curl. Scores are provisional
   board readings, not official totals.

The workbench's own UI (`prototype/workbench.html`, port 8766) still works on the same data
directory, one server at a time.

### Multi-camera (`player.html` → `services/llm-video`)

1. You drop a video and choose *Multi-camera*; it is stored in `media/`, and the home page
   calls `analyze` at once, with the settings last used in the player (none: the service's
   defaults), then opens the player. If the analysis cannot start (another one is running, the
   model endpoint does not answer, a key is missing), the player says why.
2. The player's *Analysis* settings hold the model backend, endpoint, model, input mode and
   concurrency, with *Analyse* and *Cancel*; `health` reports the pipeline environment, the
   YOLO weights, ffmpeg and whether the model endpoint answers or a Gemini key is set.
3. While it runs, the player shows the steps. One job runs the same stages as the desktop app's Preprocess tab (split, frames,
   stones, cuts, cut scoring, clip set, contact sheets), then classifies each clip like its
   Analyze tab. A second analysis of the same video reuses the clip set, so trying another
   model only re-runs classification.
4. The player plays the source video with each throw placed on the source timeline. A toggle
   also lists the clips the model judged not to be throws. The right card shows the clip's
   contact sheet, the model's reason and confidence, and the camera-cut information, and lets
   you correct a verdict (saved the same way as the desktop app's Watch tab).

Runs are written in the desktop app's own formats under `runs/`, so a run started on the web
opens in the PySide6 app and the other way round.

### Where this flow came from

The pages keep the redesign from `claude/ui-redesign` (video cards on the home page, one layout
and top bar for a video's pages, light and dark themes). The camera question, the gamesheets and
deleting a video came from the `claude/multicam-demo` branch, whose multi-camera mode showed
preloaded, made-up throws: here multi-camera runs the real llm-video pipeline, and static camera
runs the game state pipeline instead of the fixed-camera detector. `apps/gui/README.md`
describes the pages in full.

## 6. Developing

**Pages.** Plain HTML and JavaScript, no build and no libraries. Edit a file under
`apps/gui/web/` and reload; with `scripts/dev.sh` there is nothing to restart. Shared styles are
in `app.css` (light and dark themes through CSS variables), and `ui.js` (loaded in every page's
`<head>`) handles the theme button and the "?" popovers. Keep API calls in the facades.

**Changing a contract.** Change `MODES_API.md` (or the service's `API.md`), then the service and
the facade in the same commit, so the two sides never disagree.

**Services.** Both HTTP layers use only the Python standard library; heavy packages are
imported only inside pipeline stages, which run as subprocesses in the pipeline's own Python.
That is why the service tests run with nothing but pytest. Run a service alone with
`python3 -m api.server` from its folder (`--fake` for the made-up pipeline). When you change the
pipeline itself, keep the source project's own rules: `services/gamestate/AGENTS.md` (evidence
and baseline preservation) and the ruff/basedpyright gates in `services/llm-video/pyproject.toml`.

**Tests.**

```bash
(cd services/gamestate && python3 -m pytest -q api/tests)                 # static camera API (fake pipeline)
(cd services/gamestate && PYTHONPATH=. python3 -m pytest -q prototype/tests)   # workbench; many need OpenCV
(cd services/llm-video && python3 -m pytest -q api/tests)                 # multi-camera API (fake pipeline, stub model server)
(cd services/llm-video && uv run --no-sync python tests/smoke_test.py)    # pipeline smoke test, needs uv sync
```

Both flows have browser tests in `apps/gui/tests/e2e.cjs`, against `scripts/dev.sh --fake` (see `apps/gui/README.md`).

**Data.** Uploaded videos, calibrations, runs and results live in each service's data folders
(`services/gamestate/workbench-data/`, `services/llm-video/media/` and `runs/`, or the `/data`
volumes in Docker). All of them are ignored by git.

## 7. Where the code came from

`services/gamestate` and `services/llm-video` are copies, made on 2026-12-21, of
`csi4900-curling/gamestate-explorations` and `csi4900-curling/llm-video-processing`. Their code,
docs and tests came over unchanged; the `api/` folders, `Dockerfile`s, `API.md` and `SERVICE.md`
are new. The large evidence data of `gamestate-explorations` (`validation/`, feasibility frames,
sources and results, research footage audits) stayed in its repository; fetch it from there if
you need to reproduce its evaluations. From now on, change the code here.

## 8. Known limits

* The real pipelines were not run as part of the merge: the models and GPUs are not in the
  repository. The service tests and the fake pipelines cover the web side end to end.
* The static camera (game state) pipeline is a development pipeline; `services/gamestate/README.md` lists
  what is still unverified (reliability on unseen matches, stone identity, position accuracy).
* The player of a multi-camera video can make the service contact the model endpoint typed in it, so keep the GUI on
  `127.0.0.1` (the default) unless everyone who can reach it may do that.
