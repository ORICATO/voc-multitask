#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
(
    flock -n 9 || { echo "Experiment already running"; exit 1; }
    if ! test -s cloud_head_summary.json; then
        python -u run_heads.py 2>&1 | tee cloud_head.log
    fi
    python -u export_heads.py
    echo HEAD_EXPORT_COMPLETE
) 9>head_run.lock
