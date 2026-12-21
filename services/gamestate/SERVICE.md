# Running the game-state pipeline as the GUI's static camera service

`api/` puts the app-workbench behind the GUI's camera API, so the GUI can upload a **static
camera** video, calibrate it (`apps/gui/web/calibrate.html`), run the pipeline and show every
throw (`sheets.html`, `player.html`). The workbench itself (`prototype/workbench.py`, its UI on port 8766) is
unchanged; the service reuses it rather than reimplementing anything.

## How the adapter maps onto the workbench

| GUI / API | workbench |
|---|---|
| video id `v` (from the file name) | `<data>/gui/videos/<v>.json` links it to the workbench's 12-hex video id; videos the workbench registered itself get an id at startup |
| `upload` | streamed into `<data>/uploads/`, then `Workbench.register_video` (ffprobe when OpenCV is missing) |
| `video` | `Workbench.playback_path` (fast-start copy of fragmented MP4s), served with Range |
| `calib/*` | the workbench's `CalibrationStore` (frames, preview = template fit + registration check, confirm), template mode of its editor; `rink_template.edit_hog_handle` for the hog handle |
| `analyze` | `Workbench.submit` = `prepare` (snapshot of code, configs and calibration bundle into `jobs/<id>/`) + `execute` on the workbench's single worker |
| Job `steps` | the five stages of `Workbench.execute`, from `jobs/<id>/job.json` and `stages.json` |
| `cancel` | `Workbench.cancel` (terminates the stage's process group) |
| `results` | `jobs/<id>/result/throws/effects.json`, `score-and-rocks.json`, `summary.json` (see `api/results.py`) |
| `links` | the workbench's result pages under `result-files/<v>/` |

`api/bench.py` subclasses `Workbench` (`ServiceWorkbench`): the calibration store is chosen
when first used (the workbench's own when OpenCV, NumPy and SciPy import, otherwise a lite
store that only extracts frames with ffmpeg), uploads fall back to ffprobe, and in fake
mode `execute` runs `api/fake.py`. Jobs, calibrations and results stay in the workbench's
layout, so the workbench UI can open the same data directory (one server at a time).

The service's HTTP layer uses the standard library only; heavy packages are imported only
by the pipeline stages, which run as subprocesses in the profile's own Python environment.

## Run it locally

```sh
cd services/gamestate
python3 -m api.server --port 8102                      # real pipeline (see assets below)
python3 -m api.server --port 8102 --fake               # demo: fake stages, built-in example results
python3 -m api.server --fake --web ../../apps/gui/web  # then open http://127.0.0.1:8102/calibrate.html?v=<id>
python3 -m pytest -q api/tests                         # the service's tests (numpy + pytest; ffmpeg for most)
```

`--fake` (or `CSD_FAKE_PIPELINE=1`) is never the default. `health.problems` says it is on,
every result is marked `fake`, and the page shows a warning over the throws.

## What must be provided for real analyses

Nothing below is in the repository (sizes and licences); the profile
(`prototype/config/workbench.json`, or `--profile`/`CSD_GAMESTATE_PROFILE`) says where each is.
Relative paths are relative to `services/gamestate/`.

| profile key | what |
|---|---|
| `inference_python` (`.venv-detector/bin/python`) | Python 3.13 with the detector, tracking and colour packages (`requirements-tracking.txt`, `requirements-colour.txt`, `requirements-state.txt`) |
| `detector_checkpoint`, `detector_export` | `research/shared-stone-detector-2026-10-22/stones_v4.pt` and its OpenVINO export |
| `detector_backend` | `openvino_gpu` needs an Intel GPU and the OpenCL runtime in `runtime_environment` (`OCL_ICD_VENDORS`, `LD_LIBRARY_PATH`); use a `pytorch` profile (and `detector_device`) for CPU |
| `colour_dependencies`, `colour_cache` | OpenCLIP packages and the ViT-B-32 weights (the stage runs offline) |
| `match_config` → `ocr_model_dir`, `camera_foreground_checkpoint` | RapidOCR models (`validation/.../ocr-models`) and `models/camera-foreground/yolov8n-seg.pt` |

The service's own Python needs OpenCV, NumPy and SciPy (`requirements.txt`) to check and save
calibrations; without them `health` says so and calibration stops at aligning the template.
`GET health` lists every missing item as a sentence; the GUI shows them.

## Container

`Dockerfile` (build from `services/gamestate/`): Python 3.13 slim with ffmpeg, installs
`requirements.txt`, serves on `0.0.0.0:8102` with the data directory in the `/data` volume.
Mount the pipeline assets at the profile's paths (for example `.venv-detector/`,
`research/shared-stone-detector-2026-10-22/`, `models/`, `validation/` under `/app`), or mount
a profile of your own and set `CSD_GAMESTATE_PROFILE`. A venv must have been built for the
container's Python and libraries. Without them the container still lists, uploads, calibrates
(the fitter is installed) and serves earlier results; `CSD_FAKE_PIPELINE=1` gives a demo.
