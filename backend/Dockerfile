# Curling shot detector, backend: the HTTP API (api/server.py) and the detection engine
# (csd/, scripts/, tools/). CPU only: Python 3.13, OpenCV, ffmpeg.
#
#   docker compose up -d --build                 the API on port 8001, for the frontend
#   docker compose run --rm csd                  command line: fetch videos if needed -> proxies -> detect -> pages
#
# The compose file mounts this folder at /app, so data/, calib/, shots/, report/ and
# review/ land in the working copy.
FROM python:3.13-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Exact versions the published results were produced with.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --root-user-action=ignore -r /tmp/requirements.lock

# HOME=/tmp: writable whatever uid compose runs as (gdown and matplotlib keep caches there).
# CSD_BIND: the API listens on all interfaces inside the container; docker-compose.yml
# publishes the port on CSD_HOST (127.0.0.1 by default).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CSD_BIND=0.0.0.0 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY --chown=1000:1000 . .
RUN mkdir -p data && chown 1000:1000 data
USER 1000:1000

EXPOSE 8001
ENTRYPOINT ["bash", "scripts/pipeline.sh"]
CMD ["serve"]
