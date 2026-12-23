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
    flock -n 9 || exit 0
    expected=3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81
    if [ ! -s teacher_pretrained.safetensors ]; then
        if [ -f teacher_pretrained.partial ]; then
            for _ in {1..20}; do
                [ -s teacher_pretrained.safetensors ] && break
                sleep 5
            done
        fi
        if [ ! -s teacher_pretrained.safetensors ]; then
            curl --fail --location --retry 2 --connect-timeout 20 --max-time 500 \
                -o pretrained_fetch.partial \
                https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k/resolve/main/model.safetensors
            echo "$expected  pretrained_fetch.partial" | sha256sum -c -
            mv pretrained_fetch.partial teacher_pretrained.safetensors
        fi
    fi
    echo "$expected  teacher_pretrained.safetensors" | sha256sum -c -
    python -u run_pilot.py \
        --winner "$root/wsp_mix_20261206_v1/winners/historical_head/winner.pth" \
        --pretrained "$PWD/teacher_pretrained.safetensors"
) 9>pilot.lock
