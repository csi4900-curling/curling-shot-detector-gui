# Curling Shot Detector: backend

Finds the time of every stone delivery in fixed-camera wheelchair-curling training videos,
and serves it over an HTTP API for the frontend (the GUI, in its own folder or repository).
It runs on a CPU and takes about 3–4.5 minutes per 2-hour video.

This is a prototype. On the five training videos it found 730 deliveries. A blind visual
check estimated about 87% of them are real (99% of those with confidence ≥ 0.8), and it
found 94% of the stone crossings the checkers could see. [REPORT.md](REPORT.md) explains
the method and the accuracy in full.

Two parts:
* **API** (`api/server.py`): videos, uploads, frames for calibration, calibrations,
  detection jobs and results, over HTTP. The frontend's `API.md` is the contract.
* **Engine** (`csd/`, `scripts/`, `tools/`): proxies, detection, per-end summaries and the
  review page. It runs from the command line too.

## Run (Docker)

```bash
docker compose up -d --build
```

The API listens on port 8001, on the Docker network `csd` as `csd-backend` (which the
frontend uses) and on <http://localhost:8001/api/videos> (for tools and tests). Then start
the frontend from its folder and open <http://localhost:8000/>.

Uploaded videos, calibrations and results are written into this folder, which the compose
file mounts into the container. `docker compose down` stops the API.

### The training videos

The five training videos are in a public Google Drive folder (link in
[CLAUDE.md](CLAUDE.md)). They are already calibrated (`calib/`) and their results are
committed. To download them and run everything from the command line:

```bash
docker compose run --rm csd          # downloads the videos if data/videos is empty, makes proxies, detects, builds pages
```

One step at a time: `docker compose run --rm csd fetch | proxies | detect [VIDEO..] | pages`.
Videos are never committed (`data/` is in `.gitignore`).

## Outputs

| file | content |
|---|---|
| `calib/<video>.json` | the hog-line gates of each video (written by the GUI's editor) |
| `shots/<video>.csv` | `shot_idx,time_s,confidence`, one row per delivery |
| `shots/<video>_detail.csv` | adds the sheet, direction, hog-line crossing time and fit statistics |
| `shots/ends.csv` | detections grouped into ends per sheet |
| `review.html` | three thumbnails per detection, ✓/✗ buttons, verdicts exported as CSV |
| `report/` | per-video timelines and summaries |

`time_s` is when the stone is in play:
* **Delivered from the end the camera watches:** the moment it crosses the hog line.
* **Delivered from the far end:** the camera only sees it arrive. Its time is the
  crossing minus 13 s, an estimate.

`review.html` opens straight from the disk. Its *open in player* links go to the
frontend's player at `http://localhost:8000/player.html`; `CSD_PLAYER_URL` changes that
when `scripts/make_review.py` builds the page.

## API

| endpoint | does |
|---|---|
| `GET /api/videos` | every video in `data/videos/` and `data/proxies/`, with its status |
| `POST /api/upload?name=` | the request body is the file: saved to `data/videos/uploads/`, proxy started |
| `GET /api/video?v=&kind=proxy\|source` | the video file, with Range support |
| `GET /api/frame?v=&mode=frame\|median\|trail&t=` | 1280×720 JPEG for the calibration editor |
| `GET`/`POST /api/calib?v=` | read / validate and save `calib/<video>.json` |
| `POST /api/process?v=` | queue proxy (if missing) → detection → per-end summary |
| `GET /api/job?v=` | job state, step progress, log tail |
| `GET /api/shots[?v=]` | detected deliveries of one video, or of all |

Every request must be addressed to localhost, an IP address or a name in
`CSD_ALLOWED_HOSTS`; POST needs the header `X-CSD: 1`; requests from other web sites are
refused. Everything outside `/api/` answers 404: the pages belong to the frontend.

## Settings

All optional. Put them in a `.env` file next to `docker-compose.yml`; `.env.example` lists
them.

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8001 | port of the API on this machine |
| `CSD_HOST` | 127.0.0.1 | address the API is published on; `0.0.0.0` for a frontend on another machine (there is no login) |
| `CSD_NETWORK` | `csd` | Docker network shared with the frontend |
| `CSD_ALLOWED_HOSTS` | empty | extra host names requests may be addressed to: through the frontend, the name its users open it with (localhost and IP addresses always work) |
| `CSD_JOBS` | 1 | videos detected in parallel by `docker compose run --rm csd` |
| `CSD_DRIVE_URL` | the training folder | where `fetch` downloads videos from |
| `CSD_UID`, `CSD_GID` | 1000 | Linux: your `id -u` / `id -g`, so files written into this folder belong to you |

## Without Docker

Needs Python and ffmpeg (tested with Python 3.13 and ffmpeg 6.1 and 7.1).

```bash
pip install -r requirements.lock     # exact versions used for the results (requirements.txt: ranges)
python3 api/server.py                # the API on http://localhost:8001/
scripts/pipeline.sh all              # or the command-line pipeline
```

`scripts/pipeline.sh` runs `python3`; set `PYTHON=/path/to/python` to use a virtual
environment's interpreter instead. A frontend in Docker cannot reach an API bound to
127.0.0.1 on the host; start it with `--bind 0.0.0.0` and point the frontend's
`CSD_BACKEND_URL` at this machine's address.

## Tests

```bash
python -m unittest discover -s tests          # 17 tests; need ffmpeg; write only to temporary folders
docker compose run --rm csd python -m unittest discover -s tests
```

The frontend's `tests/e2e.cjs` runs detection through the pages, the gateway and this API.

## How it works

1. **Proxy.** Each video is converted to 640×360 at 10 fps (`scripts/make_proxies.sh`).
2. **Gates.** Per sheet, a gate is a band across the hog line. Its geometry comes from
   the calibration (`csd/calib.py`).
3. **Motion features.** For each frame, `csd/features.py` measures stone-sized, compact
   moving blobs in the gate. People and wheelchairs are kept apart as larger blobs.
4. **Deliveries.** `csd/events.py` finds peaks of stone-like motion. A straight-line fit
   of position against time gives the direction and the hog-line crossing. Confidence
   combines how strong and steady the motion is, how fast the stone moves, and whether
   people are near the gate. A cleanup keeps one event per sheet within 15 s.
5. **Summaries.** `scripts/analyze.py` groups deliveries into ends; `scripts/make_review.py`
   builds the review page.

The API runs these steps as subprocesses, one job at a time. [REPORT.md](REPORT.md) covers
the detector's failure modes and next steps, and the app's choices, limits and tests
(section 11).

## Layout

```
api/server.py        the HTTP API and the job runner
csd/                 engine: calib.py, features.py, events.py
scripts/             engine steps: pipeline.sh, make_proxies.sh, detect.py, analyze.py,
                     make_review.py, score_judging.py; serve.py (static files with Range)
tools/               calibration and inspection helpers (median frames, motion trails, ...)
calib/               one calibration per video
shots/, report/      results for the training videos
review.html, review/ the review page and its thumbnails
tests/test_api.py    unit tests (API and engine on synthetic clips)
data/                videos, proxies, caches (not committed)
Dockerfile, docker-compose.yml, .env.example
REPORT.md            method, runtime, accuracy, failure modes, next steps
```
