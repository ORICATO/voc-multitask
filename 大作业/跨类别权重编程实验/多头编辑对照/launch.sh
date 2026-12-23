#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u run7.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert (out / "summary.json").is_file()
with zipfile.ZipFile("general7_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.stat().st_size < 24*1024**2:
            z.write(path)
    for name in ("cloud.log", "run7.py", "editor7.py", "launch.sh"):
        z.write(name)
PY
base64 -w100 general7_results.zip > general7_results_b64.txt
cp general7_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../general7_results_latest.txt
if [ "$(wc -c < general7_results_b64.txt)" -gt 3000000 ]; then
    split -l 9000 -d -a 3 --additional-suffix=.txt general7_results_b64.txt general7_part_
fi
