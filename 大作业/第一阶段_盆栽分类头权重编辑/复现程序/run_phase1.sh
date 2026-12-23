#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE="${BASE:-/workspace/voc_epoch21_verify_20261204}"
DATA="${DATA:-/workspace/test_3/VOCdataset}"
export PYTHONPATH="$BASE/baseline_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p results
python -c 'import numpy, scipy, torch, timm; print(torch.__version__, torch.cuda.get_device_name(), timm.__version__, numpy.__version__, scipy.__version__)'
python extract_features.py --code "$BASE/_train" --weights "$BASE/best_epoch21_model.pth" --data "$DATA" --reference "$BASE/results_epoch21" --out cache.npz
python experiment.py --cache cache.npz --candidates llm_candidates --out results
python verify_patches.py --code "$BASE/_train" --weights "$BASE/best_epoch21_model.pth" --data "$DATA" --patches results/patches.npz --per-image results/per_image.csv --out results/regression.json
cp cache.json results/cache.json
python -m zipfile -c phase1_verified_results.zip results
printf '%s\n' PHASE1_COMPLETE
