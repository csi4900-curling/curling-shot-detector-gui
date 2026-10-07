#!/usr/bin/env bash
# Make 640x360 / 10 fps H.264 proxies of every source video.
# Usage: scripts/make_proxies.sh [SRC_DIR] [OUT_DIR]
set -euo pipefail
SRC=${1:-data/videos}
OUT=${2:-data/proxies}
mkdir -p "$OUT"
find "$SRC" -name '*.mp4' | sort | while read -r f; do
  name=$(basename "$f" .mp4)
  dst="$OUT/$name.mp4"
  if [[ -s "$dst" ]]; then echo "skip $dst"; continue; fi
  echo "proxy $f -> $dst"
  start=$(date +%s)
  # -g 20: keyframe every 2 s so the browser player seeks quickly.
  ffmpeg -nostdin -hide_banner -loglevel error -y -i "$f" \
    -vf "fps=10,scale=640:360" -an \
    -c:v libx264 -preset veryfast -crf 28 -g 20 -pix_fmt yuv420p \
    -movflags +faststart "$dst.tmp.mp4"
  mv "$dst.tmp.mp4" "$dst"
  echo "  done in $(( $(date +%s) - start )) s"
done
