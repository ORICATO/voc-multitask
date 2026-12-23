#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="${VOC_CLOUD_ROOT:-/workspace/voc_epoch21_verify_20261204}"
data="${VOC_CLOUD_DATA:-/workspace/test_3/VOCdataset}"
export VOC_BASE="${VOC_BASE:-$root/best_epoch21_model.pth}"
export VOC_PROJECT="$PWD/project"
export PYTHONPATH="$root/baseline_deps:$root/_train/vendor:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$VOC_PROJECT/基线（不包括权重）" "$VOC_PROJECT/三任务综合优化_单次前向" "$VOC_PROJECT/第21轮 Cloud Studio 验证"
ln -sfn "$root/_train" "$VOC_PROJECT/基线（不包括权重）/_train"
ln -sfn "$data" "$VOC_PROJECT/VOCdataset"
ln -sfn "$PWD/overall_rules.py" "$VOC_PROJECT/三任务综合优化_单次前向/overall_rules.py"
ln -sfn "$PWD/val_ids.txt" "$VOC_PROJECT/第21轮 Cloud Studio 验证/val_ids.txt"
test -s "$VOC_BASE"
test -s "$data/split_trainval.txt"
test -s "$root/_train/data.py"
python - <<'PY'
import json,platform,socket,torch
from datetime import datetime,timezone
from pathlib import Path
assert torch.cuda.is_available()
record=dict(host=socket.gethostname(),platform=platform.platform(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),utc=datetime.now(timezone.utc).isoformat())
Path("cloud_environment.json").write_text(json.dumps(record,indent=2))
print(record,flush=True)
PY
python -u run_wsp.py fit spatial semantic robust
python -u run_wsp.py score baseline small_thin crowded confusion coverage imaging task_preserve
python -u run_wsp.py score baseline imaging --conditions dark contrast blur noise
python -u analyze_targets.py
python -u boundary_audit.py
python -u verify_outputs.py
python - <<'PY'
import json,zipfile
from pathlib import Path
files=[p for p in Path(".").rglob("*") if p.is_file() and "project" not in p.parts and
       p.suffix in {".json",".py",".sh",".gz",".txt"} and "__pycache__" not in p.parts]
with zipfile.ZipFile("cloud_results.zip","w",zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
    for p in files: archive.write(p)
summary=json.loads(Path("verification.json").read_bytes())
print("CLOUD_WSP_COMPLETE",json.dumps(summary["metrics"]),flush=True)
PY
