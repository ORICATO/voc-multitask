#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
flock -x ../matrix8_eval_gpu.lock python -u scale8.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
out = Path("output")
assert (out / "summary.json").is_file()
with zipfile.ZipFile("scale8_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.suffix not in {".pt", ".pth"}:
            z.write(path)
    for name in ("cloud.log", "scale8.py", "launch.sh"):
        z.write(name)
PY
base64 -w100 scale8_results.zip > scale8_results_b64.txt
cp scale8_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../scale8_results_latest.txt
if [ "$(wc -c < scale8_results_b64.txt)" -gt 3000000 ]; then
    split -l 9000 -d -a 3 --additional-suffix=.txt scale8_results_b64.txt scale8_part_
fi
