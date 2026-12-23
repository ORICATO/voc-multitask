#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u ablation6.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert (out / "summary.json").is_file()
with zipfile.ZipFile("ablation6_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.suffix not in {".pt", ".pth"}:
            z.write(path)
    for name in ("cloud.log", "ablation6.py", "launch.sh"):
        z.write(name)
PY
base64 -w100 ablation6_results.zip > ablation6_results_b64.txt
cp ablation6_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../ablation6_results_latest.txt
if [ "$(wc -c < ablation6_results_b64.txt)" -gt 3000000 ]; then
    split -l 9000 -d -a 3 --additional-suffix=.txt ablation6_results_b64.txt ablation6_part_
fi
