#!/usr/bin/env bash
# One entry point for the whole pipeline (the Docker image's entrypoint; also
# runs on a host that has ffmpeg and requirements.txt installed).
#
#   scripts/pipeline.sh all              fetch (only if data/videos has no video) -> proxies -> detect -> pages
#   scripts/pipeline.sh fetch            download the Drive folder into data/videos/ (skips files already there)
#   scripts/pipeline.sh proxies          data/videos/**/<name>.<mp4|mov|m4v|mkv|avi|webm> -> data/proxies/<name>.mp4 (640x360, 10 fps)
#   scripts/pipeline.sh detect [VIDEO..] shots/<video>.csv (default: every video with a calib file and a proxy)
#   scripts/pipeline.sh pages            shots/ends.csv, report/timeline_*.png, review.html, player.html
#   scripts/pipeline.sh serve            the app on $CSD_PORT: drop a video, calibrate it, run, watch
#                                        (scripts/app.py; also serves player.html / review.html)
#   scripts/pipeline.sh <command ...>    anything else runs as is (bash, python ..., ffprobe ...)
#
# Environment: CSD_DRIVE_URL (Drive folder), CSD_JOBS (videos detected in
# parallel, default 1), CSD_PORT (server port, default 8000), PYTHON (default python3).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
DRIVE_URL=${CSD_DRIVE_URL:-https://drive.google.com/drive/folders/1irXewr7pjKqxPxTnEUixtgNO7SzVvlc1?usp=sharing}
JOBS=${CSD_JOBS:-1}

step() { echo "== $* ($(date +%H:%M:%S))"; }

fetch() {
  step fetch
  mkdir -p data/videos
  "$PY" -m gdown --folder "$DRIVE_URL" -O data/videos/ --continue --retries 3
}

proxies() {
  step proxies
  bash scripts/make_proxies.sh data/videos data/proxies
}

detect() {
  step detect
  local vids=("$@") p v
  if [[ ${#vids[@]} -eq 0 ]]; then
    for p in data/proxies/*.mp4; do
      [[ -e $p ]] || continue
      v=$(basename "$p" .mp4)
      if [[ -f calib/$v.json ]]; then
        vids+=("$v")
      else
        echo "skip $v: no calib/$v.json (copy one from a video filmed from the same spot)" >&2
      fi
    done
  fi
  if [[ ${#vids[@]} -eq 0 ]]; then
    echo "no video has both data/proxies/<name>.mp4 and calib/<name>.json" >&2
    exit 1
  fi
  "$PY" scripts/detect.py --jobs "$JOBS" "${vids[@]}"
}

pages() {
  step pages
  "$PY" scripts/analyze.py
  "$PY" scripts/make_review.py
  "$PY" scripts/make_player.py
}

cmd=${1:-all}
[[ $# -gt 0 ]] && shift
case $cmd in
  all)
    if ! find data/videos \( -type f -o -type l \) \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.m4v' \
      -o -iname '*.mkv' -o -iname '*.avi' -o -iname '*.webm' \) -print -quit 2>/dev/null | grep -q .; then fetch; fi
    proxies
    detect
    pages
    step done
    ;;
  fetch | proxies | pages) "$cmd" ;;
  detect) detect "$@" ;;
  serve | app) exec "$PY" scripts/app.py ;;   # listens on $CSD_BIND (127.0.0.1; 0.0.0.0 in the image)
  *) exec "$cmd" "$@" ;;
esac
