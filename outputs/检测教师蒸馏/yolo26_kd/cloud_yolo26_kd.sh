#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
lab=/workspace/voc_lab4
teacher_run="$root/yolo26l_teacher_20261207"
export VOC_PILOT="$root/det_teacher_pilot_v1"
export VOC_SELECTIVE="$VOC_PILOT/selective_v1"
export YOLO_TEACHER_CODE="$teacher_run"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export VOC_BASE="$root/best_epoch21_model.pth"
export PYTHONPATH="$PWD:$VOC_SELECTIVE:$YOLO_TEACHER_CODE:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false

run="$PWD/run"
split="$VOC_PILOT/run/split.json"
dataset=/workspace/test_3/VOCdataset
teacher_python="$lab/.venv/bin/python"
student_python="$(command -v python)"
mkdir -p "$run"

(
    flock -n 8 || exit 0
    flock -w 120 9
    test -s "$split"
    test -s "$VOC_SELECTIVE/student.py"
    test -s "$YOLO_TEACHER_CODE/eval_yolo_official.py"
    test -d "$dataset/trainval/trainval_images"

    weight_sha=9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26
    weights="$lab/yolo26l.pt"
    if ! printf '%s  %s\n' "$weight_sha" "$weights" | sha256sum -c --status -; then
        weights="$run/yolo26l.pt"
        if ! printf '%s  %s\n' "$weight_sha" "$weights" | sha256sum -c --status -; then
            curl --fail --location --retry 2 --connect-timeout 20 --max-time 240 \
                https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt \
                --output "$weights.partial"
            printf '%s  %s\n' "$weight_sha" "$weights.partial" | sha256sum -c -
            mv "$weights.partial" "$weights"
        fi
    fi
    printf '%s  %s\n' "$weight_sha" "$weights" | sha256sum -c -
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    if ! test -s "$run/budget_start.txt"; then
        date +%s > "$run/budget_start.partial"
        mv "$run/budget_start.partial" "$run/budget_start.txt"
    fi
    deadline=$(( $(cat "$run/budget_start.txt") + 7200 ))
    if test "$(date +%s)" -ge "$deadline"; then
        echo YOLO26_KD_BUDGET_EXPIRED
        exit 75
    fi

    echo "YOLO26_KD_CACHE_START $(date -Iseconds)"
    "$teacher_python" -u cache_yolo.py --weights "$weights" --split "$split" --dataset "$dataset" \
        --output "$run" --device 0 --batch 4 --deadline-unix "$deadline"
    printf '%s  %s\n' "$weight_sha" "$weights" | sha256sum -c -
    echo "YOLO26_KD_STUDENT_START $(date -Iseconds)"
    "$student_python" -u run_yolo_kd.py --out "$run" --split "$split" --deadline-unix "$deadline"
    "$student_python" -u archive_yolo_kd.py "$run"
    echo "YOLO26_KD_END $(date -Iseconds)"
) 8>"$run/run.lock" 9>"$teacher_run/run/run.lock"
