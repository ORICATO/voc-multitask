#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
pilot="$root/det_teacher_pilot_v1"
metric="$root/wsp_backbone_20261206_v1/project/基线（不包括权重）/_train/metrics.py"
export PYTHONPATH="$PWD/packages:$pilot:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false

(
    flock -n 8 || exit 0
    flock -w 21600 9
    test -s run/pilot/selected.pt
    py=/workspace/voc_lab4/.venv/bin/python
    "$py" -u diagnose_pilot.py --pilot-dir run/pilot --data run/data/pilot.yaml \
        --split "$pilot/run/split.json" --metrics-py "$metric" --output run/pilot/diagnostic.json
) 8>run/diagnostic.lock 9>run/run.lock
