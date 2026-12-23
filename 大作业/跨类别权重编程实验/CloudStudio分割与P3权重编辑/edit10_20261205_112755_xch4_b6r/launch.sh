#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
flock -x ../matrix8_eval_gpu.lock python -u run10.py
python - <<'PYRESULT'
from pathlib import Path
import json, zipfile
here=Path.cwd()
summary=json.loads((here/"output/summary.json").read_bytes())
assert "completed_utc" in summary and (here/"output/scores.csv").is_file()
name=here.name+"_results.zip"
with zipfile.ZipFile(here/name,"w",zipfile.ZIP_DEFLATED) as z:
    for path in sorted((here/"output").iterdir()):
        if path.is_file() and path.suffix in {".json",".csv",".pt"}:
            z.write(path,path.relative_to(here))
    for f in ("run10.py","seg10.py","det10.py","launch.sh","cloud.log"):
        z.write(here/f,f)
print("RESULT_ZIP",here/name,flush=True)
PYRESULT
