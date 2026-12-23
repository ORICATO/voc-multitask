#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
out="$PWD/run/full1258"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$out"
(
    flock -n 8 || exit 0
    flock -w 21600 9
    test -s "$out/epoch20.pth"
    python -u eval_full.py --root "$out" --old-root "$PWD/run"
    if test -s verify_full_result.py; then
        python -u verify_full_result.py --root "$out" --require-ledger --require-checkpoints > "$out/verification.json"
    fi
    python - <<'PY'
import hashlib,base64,zipfile
from pathlib import Path
r=Path("run/full1258")
files=(r/"eval_full.json",r/"eval_full_instances.csv",r/"全量训练检测评估.md",r/"history.json",
       r/"split.json",r/"report.json",r/"verification.json")
out=r/"full1258_brief.zip"
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
    for path in files:
        if path.is_file():
            z.write(path,path.name)
raw=out.read_bytes()
s=base64.b64encode(raw).decode()
p=r/"full1258_transfer.txt"
p.with_suffix(".partial").write_text("\n".join(f"{i//3000:04d} {s[i:i+3000]}" for i in range(0,len(s),3000)))
p.with_suffix(".partial").replace(p)
print("FULL1258_BRIEF",len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
PY
) 8>"$out/eval.lock" 9>"$out/train.lock"
