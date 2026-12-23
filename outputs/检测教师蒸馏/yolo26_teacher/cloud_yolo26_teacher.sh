#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

root=/workspace/voc_epoch21_verify_20261204
lab=/workspace/voc_lab4
export VOC_PILOT="$root/det_teacher_pilot_v1"
export WSP_BASE_CODE="$root/wsp_backbone_20261206_v1"
export VOC_PROJECT="$WSP_BASE_CODE/project"
export PYTHONPATH="$PWD/packages:$VOC_PILOT:$root/baseline_deps:$root/_train/vendor:$WSP_BASE_CODE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false

run="$PWD/run"
prepared="$run/data"
results="$run/final"
split="$VOC_PILOT/run/split.json"
dataset=/workspace/test_3/VOCdataset
metric="$VOC_PROJECT/基线（不包括权重）/_train/metrics.py"
official="$lab/yolo26l.pt"
prior="$VOC_PILOT/run/full1258/eval_full.jsonl.gz"
truth="$VOC_PILOT/selective_v1/run/score/A0_truth.jsonl.gz"
mkdir -p "$run" "$results"

(
    flock -n 9 || exit 0
    test -s "$metric"
    test -s "$prior"
    test -s "$truth"
    test -s "$split"
    test -d "$dataset/trainval/trainval_images"

    weight_sha=9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26
    if ! printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c --status -; then
        official="$run/yolo26l.pt"
        if ! printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c --status -; then
            curl --fail --location --retry 2 --connect-timeout 20 --max-time 240 \
                https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt \
                --output "$official.partial"
            printf '%s  %s\n' "$weight_sha" "$official.partial" | sha256sum -c -
            mv "$official.partial" "$official"
        fi
    fi
    printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c -

    can_train() {
        "$1" -c 'import torch, torchvision, ultralytics; assert torch.cuda.is_available() and ultralytics.__version__ == "8.4.30"' >/dev/null 2>&1
    }
    py=""
    for candidate in "$lab/.venv/bin/python" "$lab/venv/bin/python" "$(command -v python || command -v python3)"; do
        if test -x "$candidate" && can_train "$candidate"; then py="$candidate"; break; fi
    done
    if test -z "$py"; then
        py="$(command -v python || command -v python3)"
        "$py" -m pip install --target "$PWD/packages" --no-deps ultralytics==8.4.30 ultralytics-thop polars polars-runtime-32
        can_train "$py"
    fi
    "$py" -c 'import sys, torch, ultralytics; print("RUNTIME",sys.executable,torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0))'
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    "$py" prepare_yolo.py --dataset "$dataset" --split "$split" --output "$prepared"
    if ! test -s "$run/budget_start.txt"; then date +%s > "$run/budget_start.txt"; fi
    deadline=$(( $(cat "$run/budget_start.txt") + 21600 ))

    args=(--split "$split" --weights "$official" --out "$run" --epochs 64 --batch 8 --workers 4
          --metrics-py "$metric" --deadline-unix "$deadline")
    for stage in pilot full; do
        echo "STAGE_START $stage $(date -Iseconds)"
        "$py" -u train_yolo.py --stage "$stage" --data "$prepared/$stage.yaml" "${args[@]}"
        "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["status"]=="complete", p["status"]; print("STAGE_COMPLETE",sys.argv[1],p["completed_epochs"],p["selected_epoch"],p["selected_sha256"])' "$run/$stage/report.json"
    done

    echo "STAGE_START final315 $(date -Iseconds)"
    "$py" -u eval_yolo.py --weights "$run/full/selected.pt" --split "$split" --data "$dataset" \
        --prior-ledger "$prior" --truth-ledger "$truth" --metric-code "$metric" --output "$results"
    "$py" - "$run" <<'PY'
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zipfile

run = Path(sys.argv[1])
out = run / "final"
full = json.loads((run / "full/report.json").read_bytes())
pilot = json.loads((run / "pilot/report.json").read_bytes())
weights = run / "full/selected.pt"
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
assert full["selected_epoch"] == pilot["selected_epoch"] and digest == full["selected_sha256"]
report = json.loads((out / "yolo26_teacher_summary.json").read_bytes())
with gzip.open(out / "yolo26_teacher.jsonl.gz", "rt") as ledger:
    assert sum(1 for _ in ledger) == 315
receipt = {"weights": str(weights), "sha256": digest, "size_bytes": weights.stat().st_size,
           "selected_epoch": full["selected_epoch"], "pilot_epochs": pilot["completed_epochs"],
           "validation_images": 315}
(out / "completion.json").write_text(json.dumps(receipt, indent=2) + "\n")
files = [out / "yolo26_teacher_summary.json", out / "yolo26_teacher_instances.csv",
         out / "YOLO26教师检测对照.md", out / "completion.json", run / "data/manifest.json"]
archive = out / "yolo26_teacher_brief.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(name, name.name)
    for stage in ("pilot", "full"):
        z.write(run / stage / "report.json", stage + "_training.json")
data = archive.read_bytes()
encoded = base64.b64encode(data).decode()
transfer = out / "yolo26_teacher_transfer.txt"
transfer.with_suffix(".partial").write_text("\n".join(
    f"{idx//3000:04d} {encoded[idx:idx+3000]}" for idx in range(0, len(encoded), 3000)))
transfer.with_suffix(".partial").replace(transfer)
print("YOLO26_COMPLETE", len(data), hashlib.sha256(data).hexdigest(), receipt, flush=True)
PY
) 9>"$run/run.lock"
