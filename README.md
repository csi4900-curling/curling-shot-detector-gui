# Curling shot detector

One web app for analysing curling video, from three engines:

| mode | what it does | engine | code |
|---|---|---|---|
| **Fixed camera** (the home page's *Videos*) | finds every delivery crossing the hog line in a fixed-camera video; each video has *Calibrate*, *Shots* and *Label* tabs (label shots by hand, export a CSV) | the fixed-camera CV detector (copied from `curling-cv-detector-api`) | [`apps/gui`](apps/gui), [`services/detector`](services/detector) (original: `curling-cv-detector-api`, local only, not on GitHub) |
| **Single camera** · game state | calibrates the rink on one broadcast feed, then reconstructs each throw: stone trajectories, the board before and after, points lying, ends and score | the app-workbench pipeline, from `gamestate-explorations` | [`services/gamestate`](services/gamestate) (original: [gamestate-explorations](https://github.com/csi4900-curling/gamestate-explorations)) |
| **Multi camera** · LLM video | cuts broadcast footage with camera changes into clips, and asks a vision model (local OpenAI-compatible server or Gemini) whether each clip shows a live throw | the pipeline from `llm-video-processing` | [`services/llm-video`](services/llm-video) (original: [llm-video-processing](https://github.com/csi4900-curling/llm-video-processing)) |

The browser only talks to the GUI's gateway, which forwards `/api/single/` and `/api/multi/`
to the two services and `/api/` to the fixed-camera detector:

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
  API.md               contract with the hog-line detector backend
  MODES_API.md         contract with the two camera-mode services
services/detector/     fixed camera: copy of curling-cv-detector-api (api/ + left/right pipeline)
services/gamestate/    single camera: copy of gamestate-explorations (code, docs, tests) + api/ adapter
services/llm-video/    multi camera: copy of llm-video-processing + api/ web service
scripts/dev.sh         run everything locally without Docker; dev_gateway.py = the gateway in Python
docs/ONBOARDING.md     setup, architecture, how each mode flows, how to develop
docker-compose.yml     gateway + detector + both camera-mode services; .env.example lists the settings
```

`services/detector` was copied from `curling-cv-detector-api` on 2026-12-21, with its local
data (videos, calibrations, runs, shots, models), which git ignores.

The two camera-mode services were copied from their own repositories
([gamestate-explorations](https://github.com/csi4900-curling/gamestate-explorations),
[llm-video-processing](https://github.com/csi4900-curling/llm-video-processing)) on
2026-12-21. Their large evidence data (gamestate's `validation/`, feasibility frames and
sources, research footage audits) stayed in the source repository.

## Tests

```bash
(cd services/gamestate && python3 -m pytest -q api/tests)     # single camera API
(cd services/llm-video && python3 -m pytest -q api/tests)     # multi camera API
node apps/gui/tests/e2e.cjs http://localhost:8000 ...         # GUI against the detector (apps/gui/README.md)
```
