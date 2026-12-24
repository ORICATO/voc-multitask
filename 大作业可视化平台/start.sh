#!/usr/bin/env bash
# Visual platform launcher for Linux / macOS / Cloud Studio
set -e
cd "$(dirname "$0")/.."
PORT="${PORT:-8765}"
HOST="${HOST:-0.0.0.0}"

for py in python3 python; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c "import torch, scipy, timm" >/dev/null 2>&1; then
    echo "Using Python: $py"
    export HOST PORT
    exec "$py" "可视化平台/server.py"
  fi
done

echo "Need Python with torch/scipy/timm. Install: pip install torch torchvision scipy timm" >&2
exit 1
