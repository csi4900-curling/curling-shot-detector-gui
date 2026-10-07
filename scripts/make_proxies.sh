#!/usr/bin/env bash
# Make 640x360 / 10 fps H.264 proxies of every source video.
# Usage: scripts/make_proxies.sh [SRC_DIR_OR_FILE] [OUT_DIR]
#   SRC: a directory (searched recursively for .mp4 .mov .m4v .mkv .avi .webm)
#        or a single video file.  The proxy is OUT_DIR/<file name without extension>.mp4.
#   PROXY_PROGRESS=1 adds ffmpeg's machine-readable progress (out_time_us=...) to stdout.
set -euo pipefail
SRC=${1:-data/videos}
OUT=${2:-data/proxies}
mkdir -p "$OUT"
progress=()
[[ -n ${PROXY_PROGRESS:-} ]] && progress=(-progress pipe:1 -nostats)
if [[ -f $SRC ]]; then
  list() { printf '%s\n' "$SRC"; }
else
  list() {
    # files or symlinks to files (originals kept on another disk)
    find "$SRC" \( -type f -o -type l \) \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.m4v' -o -iname '*.mkv' \
      -o -iname '*.avi' -o -iname '*.webm' \) ! -name '.*' | sort
  }
fi
list | while read -r f; do
  [[ -f $f ]] || continue   # broken symlink
  name=$(basename "$f")
  name=${name%.*}
  dst="$OUT/$name.mp4"
  if [[ -s "$dst" ]]; then echo "skip $dst"; continue; fi
  echo "proxy $f -> $dst"
  start=$(date +%s)
  # -g 20: keyframe every 2 s so the browser player seeks quickly.
  ffmpeg -nostdin -hide_banner -loglevel error -y ${progress[@]+"${progress[@]}"} -i "$f" \
    -vf "fps=10,scale=640:360" -an \
    -c:v libx264 -preset veryfast -crf 28 -g 20 -pix_fmt yuv420p \
    -movflags +faststart "$dst.tmp.mp4"
  mv "$dst.tmp.mp4" "$dst"
  echo "  done in $(( $(date +%s) - start )) s"
done
