#!/usr/bin/env bash
# One-time setup for Linux / macOS: creates .venv, installs everything and downloads the model.
# Needs internet (~3 GB for the GPU build of PyTorch + 256 MB model). See README.md.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.11 python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)'; then
  echo "[ERROR] Python 3.11 or 3.12 is required (set PYTHON=/path/to/python3.11 if it is installed elsewhere)."
  exit 1
fi
echo "Using: $PY ($("$PY" --version))"

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip

if [ "$(uname)" = "Darwin" ]; then
  echo "macOS: installing the standard PyTorch build (runs on CPU)."
  .venv/bin/python -m pip install torch==2.11.0
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found: installing PyTorch with CUDA."
  .venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
else
  echo "No NVIDIA GPU found: installing CPU-only PyTorch. Reconstruction will be slow, several minutes per scan."
  .venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements.txt

echo "Checking the trained model (model/best.pt)..."
.venv/bin/python -m knee.download_model

.venv/bin/python -c "import torch, monai; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
echo
echo "Setup complete. Run ./start.sh to launch the web app."
