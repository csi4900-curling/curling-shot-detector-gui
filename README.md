# Curling Shot Detector

Finds the time of every stone delivery in fixed-camera wheelchair-curling training videos.
It runs on a CPU, takes about 3–4.5 minutes per 2-hour video, and comes with a small web
app. You drop a video, mark the hog lines on a frame, and a shot player opens with every
detected delivery.

This is a prototype. On the five training videos it found 730 deliveries. A blind visual
check estimated about 87% of them are real (99% of those with confidence ≥ 0.8), and it
found 94% of the stone crossings the checkers could see. [REPORT.md](REPORT.md) explains
the method and the accuracy in full.

## Quick start (Docker)

```bash
docker compose build
docker compose up web
```

Open <http://localhost:8000/>, then:

1. **Drop a video** (MP4, MOV, M4V, MKV, AVI or WebM) on the page. It is copied to
   `data/videos/uploads/`, and a 640×360 proxy starts encoding in the background.
2. **Calibrate.** The calibration page opens by itself. For each sheet the camera sees:
   * click the two ends of the hog line in front of the house the camera watches;
   * drag the green arrow so it points down the sheet, the way a delivered stone travels;
   * check the stone size.

   The *How to calibrate* box on the page walks through it. *Clean* shows the frame
   without people, and *Motion trail* shows the path of a sliding stone.
3. **Save & run detection.** The page shows progress, then opens the shot player on the
   new video. Use ← / → to jump between deliveries; each jump starts 5 s before the shot.

The videos and every output are written into this folder, which the compose file mounts
into the container.

### The training videos

The five training videos are in a public Google Drive folder (link in
[CLAUDE.md](CLAUDE.md)). They are already calibrated (`calib/`) and their results are
committed. To get the videos and play their shots:

```bash
docker compose run --rm csd          # downloads the videos if data/videos is empty, makes proxies, detects, builds pages
docker compose up web                # then open http://localhost:8000/player.html
```

One step at a time: `docker compose run --rm csd fetch | proxies | detect [VIDEO..] | pages`.
Videos are never committed (`data/` is in `.gitignore`).

## Outputs

| file | content |
|---|---|
| `shots/<video>.csv` | `shot_idx,time_s,confidence`, one row per delivery |
| `shots/<video>_detail.csv` | adds the sheet, direction, hog-line crossing time and fit statistics |
| `shots/ends.csv` | detections grouped into ends per sheet |
| `player.html` | video and shot list: prev/next, ←/→ keys, 5-s lead-in |
| `review.html` | three thumbnails per detection, ✓/✗ buttons, verdicts exported as CSV |
| `report/` | per-video timelines and summaries |

`time_s` is when the stone is in play:
* **Delivered from the end the camera watches:** the moment it crosses the hog line.
* **Delivered from the far end:** the camera only sees it arrive. Its time is the
  crossing minus 13 s, an estimate.

## Settings

All optional. Put them in a `.env` file next to `docker-compose.yml`; `.env.example`
lists them.

| variable | default | use |
|---|---|---|
| `CSD_PORT` | 8000 | port of the app on this machine |
| `CSD_HOST` | 127.0.0.1 | address the app is published on; `0.0.0.0` makes it reachable from other machines (there is no login) |
| `CSD_ALLOWED_HOSTS` | empty | extra host names the app answers to (localhost and IP addresses always work) |
| `CSD_JOBS` | 1 | videos detected in parallel by `docker compose run --rm csd` |
| `CSD_DRIVE_URL` | the training folder | where `fetch` downloads videos from |
| `CSD_UID`, `CSD_GID` | 1000 | Linux: your `id -u` / `id -g`, so files written into the repo belong to you |

## Without Docker

Needs Python and ffmpeg (tested with Python 3.13 and ffmpeg 6.1 and 7.1).

```bash
pip install -r requirements.lock     # exact versions used for the results (requirements.txt: ranges)
python3 scripts/app.py               # the app at http://localhost:8000/
scripts/pipeline.sh all              # or the command-line pipeline
```

`scripts/pipeline.sh` runs `python3`; set `PYTHON=/path/to/python` to use a virtual
environment's interpreter instead.

## Tests

```bash
python -m unittest discover -s tests          # 14 tests; need ffmpeg; write only to temporary folders
docker compose run --rm csd python -m unittest discover -s tests
```

`tests/e2e_app.cjs` drives the real pages in a browser with Playwright. It expects a
running app with the training videos. Install it with `npm install playwright` and
`npx playwright install chromium`, then set `NODE_PATH` to that `node_modules` folder:

```bash
NODE_PATH=/path/to/node_modules node tests/e2e_app.cjs http://localhost:8000 unchanged
NODE_PATH=/path/to/node_modules node tests/e2e_app.cjs http://localhost:8000 redraw proxy_03 --run
NODE_PATH=/path/to/node_modules node tests/e2e_app.cjs http://localhost:8000 upload clip.mp4 proxy_03
```

The `redraw` and `upload` flows write calibrations and shots into the repo; restore them
with git afterwards.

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
5. **Pages.** `scripts/make_player.py`, `scripts/make_review.py` and `scripts/analyze.py`
   build the player, the review page and the per-end summary.

The app (`scripts/app.py`, `app/`) uses only the Python standard library. It writes the
calibration file and runs the steps above. [REPORT.md](REPORT.md) covers its choices,
limits and test results (section 11), and the detector's failure modes and next steps.

## Repository layout

```
app/                 the app's pages: index.html (drop a video), calibrate.html (editor)
calib/               one calibration per video (hog-line gates)
csd/                 detector: calib.py, features.py, events.py
scripts/             app.py, pipeline.sh, make_proxies.sh, detect.py, analyze.py,
                     make_player.py, make_review.py, serve.py
tools/               calibration and inspection helpers (median frames, motion trails, ...)
tests/               test_app.py (unittest), e2e_app.cjs (browser)
shots/, report/      results for the training videos
player.html, review.html, review/   generated pages
Dockerfile, docker-compose.yml, .env.example
REPORT.md            method, runtime, accuracy, failure modes, next steps
```
