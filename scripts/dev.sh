#!/usr/bin/env bash
# Runs the whole GUI without Docker: both camera-mode services and the development gateway.
#
#   scripts/dev.sh            real pipelines (each service says in its health what it lacks)
#   scripts/dev.sh --fake     made-up pipelines, no models needed: the quickest way to try the GUI
#
# Then open http://127.0.0.1:8000/. Ctrl-C stops everything this script started.
# The fixed-camera detector (services/detector, which no page uses any more) runs in Docker: docker compose up -d detector.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
FAKE=()
[[ "${1:-}" == "--fake" ]] && FAKE=(--fake)

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

(cd "$ROOT/services/gamestate" && exec "$PY" -m api.server --port 8102 "${FAKE[@]}") & pids+=($!)
(cd "$ROOT/services/llm-video" && exec "$PY" -m api.server --port 8103 "${FAKE[@]}") & pids+=($!)
"$PY" "$ROOT/scripts/dev_gateway.py" --port "${CSD_PORT:-8000}" & pids+=($!)
wait -n
