#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root="${VOC_CLOUD_ROOT:-/workspace/voc_epoch21_verify_20261204}"
lab="${VOC_YOLO_LAB:-/workspace/voc_lab4}"
export VOC_CLOUD_ROOT="$root"
export VOC_PILOT="$root/det_teacher_pilot_v1"
export VOC_SELECTIVE="$VOC_PILOT/selective_v1"
export YOLO_TEACHER_CODE="$root/yolo26l_teacher_20261207"
export VOC_YOLO_KD="$root/yolo26_kd_20261207"
export VOC_YOLO_KD_CODE="$VOC_YOLO_KD"
export VOC_FULL_KD_CODE="$root/yolo26_full_kd_20261207"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export VOC_BASE="$root/best_epoch21_model.pth"
course_train="$VOC_PROJECT/基线（不包括权重）/_train"
export PYTHONPATH="$PWD:$VOC_SELECTIVE:$YOLO_TEACHER_CODE:$VOC_PILOT:$VOC_FULL_KD_CODE:$VOC_YOLO_KD:$course_train:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false

run="$PWD/run"
split="$VOC_PILOT/run/split.json"
dataset="${VOC_FEATURE_DATA:-/workspace/test_3/VOCdataset}"
teacher_python="$lab/.venv/bin/python"
student_python="${VOC_STUDENT_PYTHON:-$(command -v python)}"
mkdir -p "$run"

(
    flock -n 8 || { echo FEATURE_KD_ALREADY_RUNNING; exit 0; }
    flock -w 120 9
    flock -w 120 10
    flock -w 120 11
    flock -w 120 12
    test -s "$split"
    test -d "$dataset/trainval/trainval_images"
    test -x "$teacher_python"
    test -s "$VOC_FULL_KD_CODE/backbone_student.py"
    test -s "$VOC_YOLO_KD/report_yolo_kd.py"
    test -s "$VOC_SELECTIVE/student.py"
    test -s "$YOLO_TEACHER_CODE/eval_yolo_official.py"
    test -s "$course_train/voc_heads/geometry.py"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    df -h "$run"

    if ! test -s "$run/deadline_unix.txt"; then
        deadline=$(( $(date +%s) + 21600 ))
        if [[ ${VOC_FEATURE_DEADLINE_UNIX:-} =~ ^[0-9]+$ ]] && (( VOC_FEATURE_DEADLINE_UNIX < deadline )); then
            deadline="$VOC_FEATURE_DEADLINE_UNIX"
        fi
        printf '%s\n' "$deadline" > "$run/deadline_unix.partial"
        mv "$run/deadline_unix.partial" "$run/deadline_unix.txt"
    fi
    deadline="$(cat "$run/deadline_unix.txt")"
    if (( $(date +%s) >= deadline )); then
        echo FEATURE_KD_BUDGET_EXPIRED
        exit 75
    fi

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
    "$student_python" -m unittest discover -s "$PWD"
    common=(--weights "$weights" --split "$split" --data-root "$dataset" --deadline-unix "$deadline")
    student=(run_feature.py --out "$run" --cache-dir "$run/teacher_cache" "${common[@]}")
    "$student_python" -u "${student[@]}" preflight
    "$teacher_python" -u feature_cache.py "${common[@]}" --out "$run/teacher_cache" --limit 32
    "$student_python" -u "${student[@]}" profile
    "$teacher_python" -u feature_cache.py "${common[@]}" --out "$run/teacher_cache"
    printf '%s  %s\n' "$weight_sha" "$weights" | sha256sum -c -
    "$student_python" -u "${student[@]}" run
    echo FEATURE_KD_END "$(date -Iseconds)"
) 8>"$run/run.lock" 9>"$VOC_FULL_KD_CODE/run/run.lock" 10>"$VOC_YOLO_KD/run/run.lock" \
  11>"$YOLO_TEACHER_CODE/run/run.lock" 12>"$root/t4_feature_kd.lock"
