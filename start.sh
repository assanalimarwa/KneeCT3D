#!/usr/bin/env bash
# Launches the web app (Linux / macOS). Open http://127.0.0.1:8000 in a browser; Ctrl+C stops it.
# Other address/port:  HOST=0.0.0.0 PORT=8080 ./start.sh   (see README.md before opening it to a network)
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "[ERROR] Run ./setup.sh first."; exit 1; }
[ -f model/best.pt ] || { echo "[ERROR] The model file model/best.pt is missing. Run ./setup.sh again to download it."; exit 1; }
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
echo "Starting... open http://$HOST:$PORT in your browser in ~15 s. Press Ctrl+C to stop."
KNEE_CKPT=model/best.pt exec .venv/bin/python -m uvicorn webapp.app:app --host "$HOST" --port "$PORT"
