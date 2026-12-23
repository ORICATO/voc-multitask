#!/usr/bin/env bash
set -euo pipefail
first="$PWD/../$(cat ../round4_current_dir.txt)"
export ROUND4_FIRST_DIR="$(cd "$first" && pwd -P)"
export PYTHONPATH="$ROUND4_FIRST_DIR:/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD; first run $ROUND4_FIRST_DIR"
python - <<'PY'
from pathlib import Path
import json, os
p = Path(os.environ["ROUND4_FIRST_DIR"])
assert p.parent == Path.cwd().parent and (p/"run4.py").is_file()
assert json.loads((p/"output/final.json").read_text())["dev_success"] is False
PY
python -u extra4.py
echo "Finished $(date -u +%FT%TZ) at $PWD"
python - <<'PY'
from pathlib import Path
import zipfile
p = Path("output")
assert p.is_dir()
with zipfile.ZipFile("extra_results.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in sorted(p.rglob("*")):
        if f.is_file() and not f.name.endswith("_edited.pt"):
            z.write(f)
    for f in ("cloud.log","launch.sh","extra4.py","spatial4.py"):
        z.write(f)
PY
base64 -w100 extra_results.zip > extra_results_b64.txt
cp extra_results_b64.txt "../.$(basename "$PWD")_transfer.tmp"
mv "../.$(basename "$PWD")_transfer.tmp" ../round4_extra_results_latest.txt
