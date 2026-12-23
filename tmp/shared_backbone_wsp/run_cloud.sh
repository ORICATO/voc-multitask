#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=/workspace/voc_epoch21_verify_20261204
DATA=/workspace/test_3/VOCdataset
export PYTHONPATH="$BASE/baseline_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo '0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f  /workspace/voc_epoch21_verify_20261204/best_epoch21_model.pth' | sha256sum --check
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python run.py --code "$BASE/_train" --weights "$BASE/best_epoch21_model.pth" --data "$DATA" --out results --batch 8 --device cuda
python check_result.py --out results --weights "$BASE/best_epoch21_model.pth" --split "$DATA/split_trainval.txt"
python - <<'PY'
from pathlib import Path
import zipfile
with zipfile.ZipFile("shared_results_verified.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(Path("results").rglob("*")):
        if path.is_file() and path.name != "winner.pt":
            z.write(path)
PY
echo WSP_CLOUD_DONE
