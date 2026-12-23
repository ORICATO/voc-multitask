#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=/workspace/voc_epoch21_verify_20261204
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_BASE="$root/best_epoch21_model.pth"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
(
    flock -n 8 || exit 0
    flock -w 21600 9
    test -s run/state.json
    if test -s run/teacher_gate.json; then
        timeout --signal=TERM --kill-after=5 260s python -u dev_native.py || echo DEV_NATIVE_AUDIT_FAILED
    fi
    python -u audit_pilot.py --root run
    python - <<'PY'
import hashlib,base64,zipfile
from pathlib import Path
root=Path("run")
simple=(list(root.glob("*.json"))+list(root.glob("*.md"))+list(root.glob("*.csv"))
        +list((root/"teacher").glob("*.json")))
archive=root/"pilot_audit.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for path in sorted(simple):
        z.write(path,path.relative_to(root).as_posix())
data=archive.read_bytes()
s=base64.b64encode(data).decode()
dst=root/"audit_transfer.txt"
partial=dst.with_suffix(".partial")
partial.write_text("\n".join(f"{i//3000:04d} {s[i:i+3000]}" for i in range(0,len(s),3000)))
partial.replace(dst)
print("PILOT_AUDIT_ARCHIVE",len(data),hashlib.sha256(data).hexdigest(),flush=True)
PY
) 8>audit.lock 9>pilot.lock
