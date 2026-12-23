#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u run4.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert out.is_dir()
with zipfile.ZipFile("round4_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.rglob("*")):
        if f.is_file() and not f.name.endswith("_edited.pt"):
            z.write(f)
    z.write("cloud.log")
    for name in ("run4.py","editor4.py","diagnostic4.py","launch.sh"):
        z.write(name)
PY
base64 -w100 round4_results.zip > round4_results_b64.txt
cp round4_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../round4_results_latest.txt
