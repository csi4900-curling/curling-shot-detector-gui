# Single camera (game state) service for the curling GUI: the app-workbench behind the GUI's
# camera-mode API (API.md, SERVICE.md). Build from services/gamestate:
#   docker build -t csd-single .
#   docker run -p 8102:8102 -v csd-single-data:/data csd-single            (add -e CSD_FAKE_PIPELINE=1 for a demo)
# The pipeline's models and inference environment are not in the image: mount them at the
# profile's paths under /app (see SERVICE.md) or mount a profile and set CSD_GAMESTATE_PROFILE.
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
COPY feasibility/requirements.txt feasibility/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV CSD_DATA_DIR=/data \
    CSD_HOST_BIND=0.0.0.0 \
    CSD_PORT_SINGLE=8102 \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8102
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8102/health', timeout=4)"
CMD ["python", "-m", "api.server"]
