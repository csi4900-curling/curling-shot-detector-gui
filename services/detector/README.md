# Curling CV detector: backend for the shot detector GUI

This backend lets [curling-shot-detector-gui](../curling-shot-detector-gui) run a group member's
left/right split-screen curling pipeline (`gamestate-explorations`). It serves the HTTP API in the
GUI's [API.md](../curling-shot-detector-gui/API.md): upload a video, calibrate it in the GUI's editor,
run detection, then browse the throws and the stones left on the board in the GUI's player.

Only the code around the pipeline was changed. `prototype/` holds the pipeline as it was in
gamestate-explorations at commit `a7e81ed` (YOLO stone detector, ByteTrack tracking, camera
registration, OpenCLIP colours, throw/board assembly). Its modules and configuration files are
byte-for-byte copies. The workbench web UI and its server, its job store and calibration editor,
and the research, validation and report material have been removed.

## Run (Docker)

```bash
cp ../curling-stone-detector/weights/stones_v4.pt models/      # or: --stones PATH below
docker compose run --rm api python scripts/fetch_models.py     # once: model files into models/
docker compose up -d --build                                   # the API, port 8001
```

Then start the GUI in its own folder (`docker compose up -d --build`) and open
<http://localhost:8000/>. The two share the Docker network `csd`; the API is `csd-backend:8001`
there, where the GUI looks by default. Either may start first. The second prints a warning that
the network exists, which is expected.

`scripts/fetch_models.py` puts these files in `models/` (gitignored):

| file | what | from |
|---|---|---|
| `stones_v4.pt` | YOLO stone detector (Ultralytics, AGPL-3.0) | copied: `../curling-stone-detector/weights/`, or `--stones PATH`; sha256 checked |
| `camera-foreground/yolov8n-seg.pt` | person masks for camera registration | Ultralytics release; must match the sha256 pinned in the pipeline's config |
| `openclip/` | OpenCLIP ViT-B-32 `laion2b_s34b_b79k` (stone colours) | Hugging Face |
| `ocr/` | RapidOCR models (scoreboard reading) | the ones shipped with the installed `rapidocr` |

## Using it from the GUI

1. **Drop a video.** It is stored in `data/videos/uploads/` and a 640×360 proxy is made for the
   player.
2. **Calibrate.** This pipeline needs more than the motion-trail detector:
   * **A house in each half of the picture** for the sheet to analyse: the house filmed by the
     left camera and the one filmed by the right camera. Do this in every camera segment.
   * Mark each house's end (A or B) correctly. Use the end of the sheet's gate for the house
     whose hog line the gate is drawn on.
   * The gate (hog line) is optional for the detector. When it is drawn on a house's own hog line
     (same sheet, same end, same half), it also constrains that camera. Its band, stone size and
     squash settings are kept for the GUI but not used.

   Saving checks each house against the pipeline's camera model. A house that fits it worse than
   3 px is refused with a message, and so is a hog line 6 px from where its house puts it.
3. **Save & run detection.** The job runs these steps, shown in the editor:

   | step | what |
   |---|---|
   | proxy | 640×360 H.264 for the player |
   | source | the video the pipeline reads (see *Halves swapped*) |
   | calibration | the pipeline's calibration bundle, built from the houses (see below) |
   | observations, stone_colours, trajectories, boards, report | the pipeline's five stages, the commands its workbench ran |
   | shots | the results converted to the GUI's shots and positions |

   Each sheet with houses in both halves is run. A second sheet replays the first one's detector
   output instead of detecting again (the pipeline's own detection-reuse mode).

The run is slow. The detector samples 5 frames per second at 1280 px, so a full two-hour game takes
hours: about 17 h of detection on a 4-core laptop CPU (1.6 s a frame). The editor's checklist shows
how much of the video the detector has read and roughly how long is left.

### Faster: the Intel GPU (Docker Desktop on Windows)

The workbench ran the detector on an Intel iGPU with OpenVINO (`openvino_gpu`). This works under
Docker Desktop on Windows through WSL2. On an i7-1065G7 (Iris Plus) it takes 0.7 s a frame instead of
1.7 s, and found the same stones in the frames compared.

1. Update the Windows Intel graphics driver: WSL2 needs a recent one (Iris Plus / Ice Lake:
   31.0.101.2145 or newer). If a laptop maker's older driver stays in use, pick the new one in
   Device Manager (Update driver, Browse my computer, Let me pick).
2. `docker compose run --rm api python scripts/fetch_models.py --openvino`: the OpenVINO export
   of the detector, in `models/stones_v4_openvino_model/`.
3. Put `COMPOSE_FILE=docker-compose.yml;docker-compose.gpu.yml` in `.env` (`:` instead of `;` on
   Linux and macOS), then `docker compose up -d --build`. `docker-compose.gpu.yml` passes the GPU
   in and selects `openvino_gpu`.

The image carries Intel's GPU runtime 24.35.30872.22, the last release for Gen8 to Gen11 GPUs (and
newer ones). The detector never falls back to the CPU: without a GPU the run stops with an error.

## How the GUI's calibration becomes the pipeline's

The pipeline does not use the GUI's homographies. For each camera segment and each half of the
picture, it loads a sealed record and checks it (`prototype/rink_calibration.py`, `load_bundle`).
`api/gui_calibration.py` makes those records with the pipeline's own camera template
(`prototype/rink_template.py`, `template_panel`). That template is a pinhole camera positioned by
the operator, the same one the workbench's calibration UI let you drag into place. Here its
seven controls are placed by least squares on your five house points, plus the gate's hog line
when one is drawn on it. The records are the same kind the workbench saved
(`operator_template_alignment`).

The pipeline registers every frame to a reference picture of the camera. For each segment, the
backend uses a median of 15 frames. It also runs the same registration self-check on that
picture as the workbench's calibration preview.

### Halves swapped

The pipeline assumes one layout: the **left** half shows a house with its hog line beyond it
(camera behind the house), and the **right** half shows a house with its hog line in front of it.
The GUI's training videos are the other way round, so the backend makes a copy of such a video
with its two halves swapped before the pipeline reads it. This is near-lossless H.264 (CRF 10),
with every frame and timestamp kept and the frame count checked. Results are mapped back to the
original halves. Which way a video is filmed is read from the houses: each house's *front*
point tells which side its hog line is on. Two houses that look the same way are refused.

## What the GUI shows, and what it does not mean

* **Shots** are the pipeline's throw candidates. The time is the **observed hog-line crossing**,
  the departure crossing when the pipeline saw it. It is not an estimated release: the pipeline
  does not estimate one, and no offset is added.
* **Confidence** is always 1.0. The pipeline gives no calibrated probability for a throw, so the
  player's *Hide shots below* filter has no effect. `pipeline_status` in `/api/shots` tells what
  the pipeline found for each throw: `board_after_throw`, `linked_across_cameras`, or
  `single_camera`.
* **Direction** is `out` when the stone was delivered from the end of the sheet's gate (end A),
  otherwise `in`. It is taken from the camera the pipeline says the stone left from.
* **Positions** are the stones in play on the receiving house's first quiet board after the throw
  (`effects.json` *review proposal*), in metres from the tee in the GUI's house frame, within
  2.5 m. Throws the pipeline could not settle are `unsettled` with no stones. `ends` is empty.
* **Gamesheets:** for the GUI's gamesheets page, each settled shot also has `sheet_stones`, which
  is every stone in play including guards, and `paths`. The paths are the delivered stone's
  observed path and those of the stones it moved, as the pipeline tracked them in the receiving
  camera: from shortly before arrival to the settled board, with gaps kept. The pipeline's own
  full two-camera trajectories are in `runs/.../result/aggregate-rink.json` and its trajectory
  viewer.
  The pipeline's own end segmentation is in `runs/.../result/score-and-rocks.json`.

The pipeline's authors are explicit that its trajectories, stone identities and positions are
development output, not validated accuracy (`docs/CURRENT_PIPELINE.md`, *Scientific boundaries*).
That stays true here. Calibrations made from GUI clicks are not ground truth either.

## Differences from the workbench's runtime

Everything the pipeline computes is unchanged. These are the environment differences:

* **Detector runtime:** by default `pytorch` on the CPU, running the `stones_v4.pt` checkpoint. The
  workbench's profile used `openvino_gpu` (an OpenVINO export on an Intel iGPU), and
  `stone_detector.py` itself notes the two may differ numerically. `docker-compose.gpu.yml` selects
  `openvino_gpu` (see *Faster: the Intel GPU*). The export is made here by Ultralytics
  (`fetch_models.py --openvino`), not the workbench's own file, which is not available.
* **Package versions:** the original repository records numpy, scipy, OpenCV, Pillow, OpenCLIP and
  torch versions, and those are pinned. Ultralytics is pinned to the version `stones_v4` was
  exported with. `rapidocr` and `onnxruntime` were not recorded, so their versions and the OCR
  models may differ (scoreboard reading only).
* **Team labels:** the workbench's defaults (`CAN`, `SWE`) are used. The GUI has no team names.
* `PYTHONUTF8=1` is set for the stages. The pipeline writes UTF-8 pages with the platform default
  encoding, which fails on Windows.

## Files

```
api/server.py           the HTTP API (the GUI's API.md)
api/runner.py           jobs: proxy, pipeline input, calibration bundle, the five stages, conversion
api/gui_calibration.py  GUI houses/hog lines -> the pipeline's sealed calibration records
api/results.py          the pipeline's aggregate-rink.json and effects.json -> shots and positions
api/profile.json        model paths and runtime (the workbench profile's values)
prototype/              the pipeline, unchanged (tests in prototype/tests)
scripts/fetch_models.py model files into models/
tests/test_api.py       tests of api/
docs/CURRENT_PIPELINE.md the pipeline's own module map
```

Written while it runs, all gitignored: `data/` (videos, proxies, swapped copies, caches),
`calib/<video>.json` (the GUI's calibrations), `runs/<video>/<time>/sheet-<name>/` (one pipeline
run: its configs, `camera-calibration.json`, `observations/`, `result/` with the pipeline's own
HTML viewers, and stage logs), and `shots/<video>.json` and `shots/<video>_positions.json` (what
the GUI reads).

After changing `api/results.py`, rewrite a finished run's shots and positions without rerunning
the pipeline:

```bash
docker compose run --rm api python -m api.runner reconvert VIDEO
```

## Tests

```bash
docker compose run --rm api python -m pytest -q tests prototype/tests
```

`tests/` checks the adapter. On synthetic cameras, it checks that the camera is recovered exactly
from the five house points, that halves are swapped correctly, and that positions match the GUI's
own house homography. It also loads the bundles through the pipeline's `load_bundle` and
converts sample pipeline outputs. `prototype/tests` is the pipeline's own suite. Tests of the
removed workbench were dropped, and one test now imports a helper from its new place.
