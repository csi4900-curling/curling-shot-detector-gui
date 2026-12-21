# The web service (the GUI's multi-camera videos)

`api/` serves the pipeline to the GUI's **multi-camera** videos (the home page and `apps/gui/web/player.html`)
under the contract in [apps/gui/MODES_API.md](../../apps/gui/MODES_API.md); the endpoints are
in [API.md](API.md). The CLI scripts and the PySide6 desktop GUI are unchanged and keep
working on the same folders.

## How it maps onto the pipeline

```
browser ── api/multi/* ── gateway ── api.server (stdlib HTTP, port 8103)
                                        │  one job at a time
                                        ▼
                         <pipeline python> api/pipeline_runner.py
                           split + frames    preprocess_video.split_video, vp_common.extract_frames
                           stones            stone_motion.main          (YOLO)
                           cuts              cut_stone_probe.main       (scenedetect)
                           cutconf           cut_conf_test.main         (YOLO)
                           clips             cut_clips.main  -> cut_clips_final/ + manifest.json
                           sheets            clip_sheet.make_sheet -> c_NNN/sheet.jpg
                           classify          classify_curling.classify_one(_gemini), per clip
```

* The runner does what the desktop **Preprocess** tab does (`PreprocessWorker`, then
  `CutClipsWorker` stages 1–5 with the same arguments), in-process through each script's
  `main(argv)`, and routes their printed progress (`[3/836]`, tqdm bars, scenedetect's cut count)
  into the job's steps. Stage 6 (preview clips) is skipped: the page plays the source video.
* Classification is the **Analyze & Label** tab's batch: the same settings dict, saved after
  every clip to `runs/<run>/gui_batches/<batch>.json`, then the CLI-format `results_*.json`.
  A batch started from the web can be opened, resumed and corrected in the desktop GUI, and the
  other way round. Corrections from the page go to `gui_batches/<batch>.overrides.json`, the
  **Watch Throws** tab's file.
* Results put each clip on the source timeline from `cut_clips_final/manifest.json`
  (`source_frames`, `config.fps`), as the Watch tab does.
* Analysing a video again reuses its newest complete clip set (unless `reuse: false`), so trying
  another model or backend only re-runs classification; an unfinished batch with the same
  backend and input mode is resumed. Cancelling stops the runner's process group; clips already
  classified stay in the batch (marked `paused`).
* The service itself imports none of the heavy modules: the runner runs with the pipeline's
  interpreter, `CSD_PIPELINE_PYTHON`, by default the project's `.venv/bin/python` when present,
  else the interpreter running the service.

The desktop code (`src/app/batch.py`) imports PySide6 at module level, so the runner carries
its own short copy of the stage list and the batch-file writing; if the GUI's stage arguments
change, change `api/pipeline_runner.py` with them.

## Running it

```sh
cd services/llm-video
uv sync                                   # once: the pipeline's dependencies (.venv)
cp .env.example .env                      # keys, if you use them
uv run --no-sync python -m api.server     # http://127.0.0.1:8103/
```

The service's own code needs only the Python standard library, so `python3 -m api.server`
works too as long as `.venv/` exists (or `CSD_PIPELINE_PYTHON` points to an interpreter that
has the project's dependencies). Through the GUI, the gateway forwards `/api/multi/` here.

To try the page without a GPU or a model, run it fake: `python3 -m api.server --fake` (or
`CSD_FAKE_PIPELINE=1`). Every analysis then writes a made-up clip set (a clip every 22 s,
contact sheets drawn by ffmpeg from the video) and deterministic made-up verdicts in the real
file formats. Health says so in its problems, and the results' summary has `"fake": true`. It
is never the default.

Docker: `Dockerfile` builds the service on python:3.13-slim with ffmpeg and the locked
dependencies minus PySide6 (`uv sync --frozen --no-install-package pyside6 …`; pyproject.toml
is unchanged, so `uv sync` still installs the desktop GUI). Data lives in the `/data` volume:
`/data/media`, `/data/runs`, and the YOLO weights at `/data/weights/stones_v4.pt`. The image
pulls torch/ultralytics, so it is large; give it a GPU (`--gpus all`) for YOLO at a usable
speed.

Tests (offline, need only pytest; ffmpeg for the synthetic video):

```sh
python3 -m pytest api/tests -q
```

## Settings (environment, or `.env` in this folder)

| variable | default | |
|---|---|---|
| `CSD_HOST`, `CSD_PORT` | `127.0.0.1`, `8103` | where to listen (`--host`, `--port`) |
| `CSD_MEDIA_DIR` | `media/` | uploaded videos (and copied-in ones); `.csd/` holds their metadata |
| `CSD_RUNS_DIR` | `runs/` | one run dir per preprocessing (same layout as the CLI) |
| `CSD_PIPELINE_PYTHON` | `.venv/bin/python`, else the service's Python | interpreter of the pipeline runner |
| `CSD_FAKE_PIPELINE` | off | `1`: fake pipeline (tests, demos) |
| `CSD_FAKE_DELAY` | `0.05` | seconds per fake step item |
| `CSD_YOLO_WEIGHTS` | `src/yolo/Stone Detector/weights/stones_v4.pt` | stone detector weights (not in git) |
| `CSD_YOLO_DEVICE` | `auto` | `auto`, `cpu` or `cuda` for the YOLO stages |
| `CSD_EXTRACT_FPS` | `1` | frames extracted per second of video (the GUI's default) |
| `CSD_MAX_UPLOAD_BYTES` | 50 GiB | larger files: copy them into the media folder |
| `CSD_LLM_BACKEND` | `openai` | default backend of the page (`openai` or `gemini`) |
| `CSD_LLM_ENDPOINT` | `http://127.0.0.1:8888/v1` | OpenAI-compatible server (in Docker: `http://host.docker.internal:8888/v1`) |
| `CSD_LLM_MODEL` | empty: the loaded model | |
| `CSD_GEMINI_ENDPOINT`, `CSD_GEMINI_MODEL` | Google AI Studio, `gemini-3.8-flash` | |
| `CSD_LLM_MODE`, `CSD_LLM_FPS`, `CSD_LLM_CONCURRENCY`, `CSD_LLM_THINKING` | `sheet`, `1`, `1`, `on` | option defaults |
| `CSD_LLM_TIMEOUT`, `CSD_LLM_RETRIES` | `300`, `3` | per request |
| `OPENAI_API_KEY` | | key of the OpenAI-compatible server, if it wants one |
| `GEMINI_API_KEY` | | Google AI Studio key |
| `GEMINI_PAID` | off | `1`: paid plan, lifts the 5 requests/minute client cap so concurrency helps |

Keys are read from the environment or `.env` by the pipeline itself; the service only reports
whether one is set. A key typed on the page is for that run only: it reaches the pipeline in
its environment and is never written to a file, a log or an answer.

The endpoint typed on the page is contacted by the service (its health check and the
classifier), so run the service only where the people who reach the GUI may make it call such
URLs — the default compose setup listens on 127.0.0.1 only.

## What needs a GPU or a model

* **Stones (YOLO) and cut scoring** run on the CPU too, slowly (a full match takes hours);
  they need the `stones_v4.pt` weights, which are not in the repository.
* **Classification** needs a vision model: a local OpenAI-compatible server (a GPU in practice)
  or a Gemini key. Without either, analysis is refused (409) with the reason before anything
  runs. If the model fails during a run, the clips it could not answer are kept as errored in
  the batch (every clip failing ends the job in error) and analysing again retries them; the
  clip set already built is reused.
* **Without the pipeline's dependencies** (`uv sync` not run) health says which modules are
  missing and analysis answers 409; uploading, listing and earlier results still work.
* Only the fake pipeline and the classifier against a stub server are exercised by the tests;
  real YOLO and model runs were not run in this environment.
