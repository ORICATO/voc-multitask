#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root="${VOC_EXPERIMENT_ROOT:-/workspace/voc_multiteacher}"
src="$root/src"
legacy="$src/legacy"
export VOC_PROJECT="$src/project"
export VOC_BASE="$root/assets/E21.pth"
export VOC_PILOT="$legacy"
export VOC_FULL_KD_CODE="$legacy/yolo26_full_kd"
export VOC_YOLO_KD_CODE="$legacy/yolo26_kd"
export YOLO_TEACHER_CODE="$legacy/yolo26_teacher"
export PYTHONPATH="$PWD:$src:$VOC_PROJECT/基线（不包括权重）/_train:$legacy/selective:$legacy/yolo26_feature_kd:$legacy/yolo26_full_kd:$legacy/yolo26_kd:$legacy/yolo26_teacher:$legacy:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false
mkdir -p "$root/runs"

python -c 'import torch; assert torch.version.hip and torch.cuda.is_available(); print("ROCm", torch.version.hip, torch.cuda.get_device_name(0))'
if ! python -c 'import cv2, safetensors, timm, ultralytics; assert ultralytics.__version__ == "8.4.30"'; then
    python -c 'import importlib.metadata as m; print("torch=="+m.version("torch")); print("torchvision=="+m.version("torchvision"))' > "$root/rocm-constraints.txt"
    python -m pip install --constraint "$root/rocm-constraints.txt" timm==1.0.31 safetensors ultralytics==8.4.30
fi

python -m unittest discover -s "$PWD"
python experiment.py prepare --root "$root"
python experiment.py run --root "$root"
