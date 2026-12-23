#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1" VOC_PILOT="$root/det_teacher_pilot_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project" VOC_BASE="$root/best_epoch21_model.pth" VOC_SCORE_MIX_CODE="$PWD"
export PYTHONPATH="$PWD:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

mkdir -p run
(
    flock -n 8 || { echo JOINT30_ALREADY_RUNNING; exit 0; }
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
    df -h .
    python -u joint30.py --base "$VOC_BASE" --split "$VOC_PILOT/run/split.json" \
        --dataset /workspace/test_3/VOCdataset --out "$PWD/run" \
        --previous "$root/e21_head_matrix_20261208/run/summary.json"
) 8>run/run.lock
