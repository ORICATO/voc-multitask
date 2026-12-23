#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
export VOC_YOLO_KD="$root/yolo26_kd_20261207"
export VOC_PILOT="$root/det_teacher_pilot_v1"
export VOC_SELECTIVE="$VOC_PILOT/selective_v1"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export VOC_BASE="$root/best_epoch21_model.pth"
export PYTHONPATH="$PWD:$VOC_YOLO_KD:$VOC_SELECTIVE:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false

run="$PWD/run"
prior="$VOC_YOLO_KD/run"
split="$VOC_PILOT/run/split.json"
py="$(command -v python)"
mkdir -p "$run"

(
    flock -n 8 || exit 0
    flock -w 120 9
    test -s "$prior/teacher_cache.jsonl.gz"
    test -s "$prior/A0_cache.jsonl.gz"
    test -s "$prior/yolo26_kd_summary.json"
    test -s "$split"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    if ! test -s "$run/budget_start.txt"; then
        date +%s > "$run/budget_start.partial"
        mv "$run/budget_start.partial" "$run/budget_start.txt"
    fi
    deadline=$(( $(cat "$run/budget_start.txt") + 7200 ))
    if test "$(date +%s)" -ge "$deadline"; then
        echo FULL_KD_BUDGET_EXPIRED
        exit 75
    fi
    echo "FULL_KD_START $(date -Iseconds)"
    "$py" -u run_full_kd.py --out "$run" --prior "$prior" --split "$split" --deadline-unix "$deadline"
    "$py" -u archive_full_kd.py "$run"
    echo "FULL_KD_END $(date -Iseconds)"
) 8>"$run/run.lock" 9>"$prior/run.lock"
