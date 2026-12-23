#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export MIX_HEADS_ROOT="$root/wsp_heads_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
(
    flock -n 9 || exit 0
    until test -s mix_metrics.json; do sleep 15; done
    python -u split_check.py
    python - <<'PY'
from pathlib import Path
import base64,zipfile,hashlib
with zipfile.ZipFile("mixed_split.zip","w",zipfile.ZIP_DEFLATED) as z:
    for name in ("split_check.json","分组复核.md"):
        z.write(name)
data=Path("mixed_split.zip").read_bytes()
s=base64.b64encode(data).decode()
Path("split_transfer.txt").write_text("\n".join(f"{i//2000:04d} {s[i:i+2000]}" for i in range(0,len(s),2000)))
print("MIX_SPLIT_COMPLETE",len(data),hashlib.sha256(data).hexdigest(),flush=True)
PY
) 9>split_run.lock
