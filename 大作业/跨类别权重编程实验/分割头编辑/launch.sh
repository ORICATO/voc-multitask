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
with zipfile.ZipFile("general7b_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=8) as z:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.stat().st_size < 24*1024**2:
            z.write(path)
    for name in ("cloud.log", "run7.py", "editor7.py", "launch.sh"):
        z.write(name)
PY
python - <<'PY'
import base64, json, os, textwrap
from pathlib import Path
root = Path.cwd()
parent = root.parent
bundle = (root / "general7b_results.zip").read_bytes()
encoded = base64.b64encode(bundle).decode("ascii")

def publish(name, content):
    final = parent / name
    stage = root / (name + ".tmp")
    stage.write_text(content, encoding="ascii")
    os.replace(stage, final)

def wrapped(piece):
    return "\n".join(piece[i:i+100] for i in range(0,len(piece),100))+"\n"

parts=[]
for i in range(0,len(encoded),640000):
    name = f"general7b_part_{len(parts):03d}.txt"
    chunk = wrapped(encoded[i:i+640000])
    (root/name).write_text(chunk,encoding="ascii")
    parts.append(name)
summary=json.loads((root/"output/summary.json").read_bytes())
sel=json.loads((root/"output/selection.json").read_bytes())
brief={"run":root.name,"parts":parts,"encoded_length":len(encoded),"finished_utc":summary["finished_utc"],"selected":summary["selected"],
       "scores":{v:{s:{m:{k:row[k] for k in ("macro_f1","mAP50","mIoU","mean")} for m,row in modes.items()} for s,modes in splits.items()} for v,splits in summary["scores"].items()},
       "candidate_dev_mean":{n:val["mean"] for n,val in sel["development"].items()},"base_reproduced":summary["baseline_within_0_001"]}
import hashlib
brief["archive_sha256"]=hashlib.sha256(bundle).hexdigest()
jsonbrief=json.dumps(brief,ensure_ascii=True,indent=2)
(root/"general7b_brief.json").write_text(jsonbrief,encoding="ascii")
publish("general7b_brief_latest.json",jsonbrief)
publish("general7b_results_latest.txt",wrapped(encoded))
PY
