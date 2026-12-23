#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
out="$PWD/run/full1258"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$out"
(
    flock -n 9 || exit 0
    expected=3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81
    printf '%s  %s\n' "$expected" teacher_pretrained.safetensors | sha256sum -c -
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    if [ ! -s "$out/budget_start.txt" ]; then date +%s > "$out/budget_start.txt"; fi
    deadline=$(( $(cat "$out/budget_start.txt") + 21600 ))
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo FULL_TEACHER_BUDGET_EXPIRED
        exit 75
    fi
    python -u teacher_full.py \
      --code "$VOC_PROJECT/基线（不包括权重）/_train" \
      --data "$VOC_PROJECT/VOCdataset" \
      --pretrained "$PWD/teacher_pretrained.safetensors" \
      --out "$out" --split "$PWD/run/split.json" --deadline "$deadline"
    if test -s "$out/epoch20.pth"; then
        echo FULL_TEACHER_READY_FOR_EVAL
    fi
) 9>"$out/train.lock"
