#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BASE=/workspace/voc_epoch21_verify_20261204
DATA=/workspace/test_3/VOCdataset
export PYTHONPATH="$BASE/baseline_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python experiment.py --code "$BASE/_train" --data "$DATA" --weights "$BASE/best_epoch21_model.pth" --cache "$BASE/phase1_plant_20261205/cache.npz" --out results
python - <<'PY'
from pathlib import Path
import zipfile
with zipfile.ZipFile("clean_plant3_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(Path("results").rglob("*")):
        if path.is_file() and not path.name.endswith("_edited.pt"):
            z.write(path)
PY
echo CLEAN_PLANT3_DONE
