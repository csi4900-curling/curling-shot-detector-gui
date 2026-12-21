# Multi camera (LLM video) web service: the pipeline + its HTTP API on port 8103.
#
#   docker build -t csd-multi services/llm-video
#   docker run --rm -p 127.0.0.1:8103:8103 -v csd-multi-data:/data \
#     -e GEMINI_API_KEY=... (or -e CSD_LLM_ENDPOINT=http://host.docker.internal:8888/v1 \
#     --add-host host.docker.internal:host-gateway) [--gpus all] csd-multi
#
# The image installs the locked dependencies (uv.lock) without PySide6: the desktop GUI is not
# needed to serve the web page. YOLO runs on the CPU unless the container gets a GPU. The YOLO
# weights are not in the repository: put stones_v4.pt in the volume and set CSD_YOLO_WEIGHTS
# (default below). Keys come from the environment, never from the image (.env is not copied).
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project \
      --no-install-package pyside6 \
      --no-install-package pyside6-essentials \
      --no-install-package pyside6-addons \
      --no-install-package pyside6-pdf \
      --no-install-package pyside6-webengine \
      --no-install-package shiboken6 \
 && rm -rf /root/.cache/uv

COPY src/ ./src/
COPY api/ ./api/

RUN useradd --create-home --uid 10001 csd \
 && mkdir -p /data/media /data/runs /data/weights \
 && chown -R csd:csd /data

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    CSD_PIPELINE_PYTHON=/opt/venv/bin/python \
    CSD_MEDIA_DIR=/data/media \
    CSD_RUNS_DIR=/data/runs \
    CSD_YOLO_WEIGHTS=/data/weights/stones_v4.pt \
    CSD_HOST=0.0.0.0 \
    CSD_PORT=8103 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

USER csd
VOLUME ["/data"]
EXPOSE 8103
HEALTHCHECK --interval=30s --timeout=40s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8103/health', timeout=35)"
CMD ["python", "-m", "api.server"]
