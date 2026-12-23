#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
lab=/workspace/voc_lab4
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_YOLO_SITE="$lab/.venv/lib/python3.11/site-packages"
export VOC_PILOT="$root/det_teacher_pilot_v1"
export PYTHONPATH="$PWD:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false CUDA_VISIBLE_DEVICES=0

mkdir -p run
(
    flock -n 8 || { echo TRANSPLANT_ALREADY_RUNNING; exit 0; }
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    df -h .
    test -d "$VOC_YOLO_SITE/ultralytics"
    python -u run.py --base "$VOC_BASE" --teacher "$lab/yolo26l.pt" \
        --split "$root/det_teacher_pilot_v1/run/split.json" \
        --dataset /workspace/test_3/VOCdataset --out "$PWD/run" "$@"
) 8>run/run.lock
