# Curling Shot Detector

Finds the time of every stone delivery in fixed-camera wheelchair-curling training videos.
You drop a video in the web page, mark the hog lines on a frame, and a shot player opens
with every detected delivery.

The project is in two parts that only talk over HTTP, each with its own Docker setup,
ready to become two repositories:

| folder | contains | runs as |
|---|---|---|
| [`frontend/`](frontend/README.md) | the GUI (home page, calibration editor, shot player, labelling page), the facade the pages call the backend through, and the nginx gateway that serves them | container `web`, port 8000 |
| [`backend/`](backend/README.md) | the HTTP API and the detection engine, the calibrations and results of the training videos, the accuracy report | container `api`, port 8001 |

[`frontend/API.md`](frontend/API.md) is the contract between them. A different detection
engine works with the GUI if it serves that API, or if the facade
(`frontend/web/facades/backend.js`) is adapted to the engine's own.

## Quick start (Docker)

```bash
cd backend  && docker compose up -d --build     # first: it creates the Docker network "csd"
cd ../frontend && docker compose up -d --build
```

Open <http://localhost:8000/>, drop a video, calibrate it, press *Save & run detection*.
To label shots by hand instead (and export them as a CSV), switch the home page to
*Labelling* first; see [frontend/README.md](frontend/README.md#labelling).
The five training videos are already calibrated; to download them and play their shots, see
[backend/README.md](backend/README.md#the-training-videos).

```
browser ──> frontend :8000 ──/api/──> backend :8001 ──> engine (proxies, detection, summaries)
```

Each folder's README has its settings, tests and layout.
