# Curling shot detector

One web app for analysing curling video. You drop a video and say how it was filmed; the
GUI then sends it to the service for that camera setup:

| camera setup | what it does | engine | code |
|---|---|---|---|
| **Static camera** | you calibrate the rink on each camera of the frame, then the pipeline reconstructs each throw: stone trajectories, the board before and after, points lying, ends and score; the throws open on the *gamesheets* (one drawing per throw) and in the player | the app-workbench pipeline, from `gamestate-explorations` | [`services/gamestate`](services/gamestate) (original: [gamestate-explorations](https://github.com/csi4900-curling/gamestate-explorations)) |
| **Multi-camera** | no calibration: the footage is cut into clips at the camera changes, and a vision model (local OpenAI-compatible server or Gemini) judges whether each clip shows a live throw; the video opens straight in the player | the pipeline from `llm-video-processing` | [`services/llm-video`](services/llm-video) (original: [llm-video-processing](https://github.com/csi4900-curling/llm-video-processing)) |

A third engine, the fixed-camera CV detector ([`services/detector`](services/detector), copied
from `curling-cv-detector-api`, local only), is still in the repository and behind the gateway's
`/api/` with its contract in `apps/gui/API.md`, but no page uses it any more.

The browser only talks to the GUI's gateway, which forwards `/api/single/` (static camera) and
`/api/multi/` (multi-camera) to the two services, and `/api/` to the detector:

```
browser ──> gateway (nginx, :8000)
              ├─ /              pages in apps/gui/web/
              ├─ /api/single/ ──> services/gamestate  (:8102)
              ├─ /api/multi/  ──> services/llm-video  (:8103)
              └─ /api/        ──> services/detector   (:8001)
```

**New here? Read [docs/ONBOARDING.md](docs/ONBOARDING.md).**

## Quick start

Try every page with made-up pipelines, no Docker, models or keys (Python 3.13 and ffmpeg):

```bash
scripts/dev.sh --fake        # then open http://127.0.0.1:8000/
```

With Docker:

```bash
cp .env.example .env         # optional; CSD_SINGLE_FAKE=1 / CSD_MULTI_FAKE=1 for a demo
docker compose up -d --build
```

Real analyses need the models and environments that are not in git (detector weights,
inference venvs, a vision model or API key): see each service's `SERVICE.md`.

## Layout

```
apps/gui/              the web GUI: static pages (web/), nginx gateway (gateway/), Dockerfile, e2e tests
  MODES_API.md         contract with the two camera services (static, multi)
  API.md               contract with the fixed-camera detector (no page uses it any more)
services/gamestate/    static camera: copy of gamestate-explorations (code, docs, tests) + api/ adapter
services/llm-video/    multi-camera: copy of llm-video-processing + api/ web service
services/detector/     fixed-camera detector: copy of curling-cv-detector-api (api/ + left/right pipeline)
scripts/dev.sh         run everything locally without Docker; dev_gateway.py = the gateway in Python
docs/ONBOARDING.md     setup, architecture, how each mode flows, how to develop
docker-compose.yml     gateway + both camera services + detector; .env.example lists the settings
```

`services/detector` was copied from `curling-cv-detector-api` on 2026-12-21, with its local
data (videos, calibrations, runs, shots, models), which git ignores.

The two camera services were copied from their own repositories
([gamestate-explorations](https://github.com/csi4900-curling/gamestate-explorations),
[llm-video-processing](https://github.com/csi4900-curling/llm-video-processing)) on
2026-12-21. Their large evidence data (gamestate's `validation/`, feasibility frames and
sources, research footage audits) stayed in the source repository.

## Tests

```bash
(cd services/gamestate && python3 -m pytest -q api/tests)     # static camera API
(cd services/llm-video && python3 -m pytest -q api/tests)     # multi-camera API
node apps/gui/tests/e2e.cjs http://localhost:8000 ...         # the GUI in a browser (apps/gui/README.md)
```
