#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
export VOC_PILOT="$root/det_teacher_pilot_v1"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$PWD:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p run
(
    flock -n 9 || exit 0
    test -s "$VOC_PILOT/run/full1258/epoch18.pth"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    python -u run_selective.py
) 9>run/selective.lock
