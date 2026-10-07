# Wheelchair curling shot detector: CPU-only runtime (Python 3.13, OpenCV, ffmpeg).
#
#   docker compose build
#   docker compose up web                  # the app: http://localhost:8000/ (drop, calibrate, run, watch)
#   docker compose run --rm csd            # command line: fetch videos if needed -> proxies -> detect -> pages
#
# The compose file mounts this repo at /app, so outputs (shots/, report/,
# review/, *.html) and data/ land in the working copy.
FROM python:3.13-slim-trixie

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Exact versions the published results were produced with.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --root-user-action=ignore -r /tmp/requirements.lock

# HOME=/tmp: writable whatever uid compose runs as (gdown and matplotlib keep caches there).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY --chown=1000:1000 . .
RUN mkdir -p data && chown 1000:1000 data
USER 1000:1000

EXPOSE 8000
ENTRYPOINT ["bash", "scripts/pipeline.sh"]
CMD ["all"]
