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

out="$PWD/run/official315"
mkdir -p "$out"
(
    flock -n 8 || exit 0
    flock -w 120 9
    official="$lab/yolo26l.pt"
    weight_sha=9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26
    if ! printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c --status -; then
        official="$out/yolo26l.pt"
        if ! printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c --status -; then
            curl --fail --location --retry 2 --connect-timeout 20 --max-time 240 \
                https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt \
                --output "$official.partial"
            printf '%s  %s\n' "$weight_sha" "$official.partial" | sha256sum -c -
            mv "$official.partial" "$official"
        fi
    fi
    printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c -
    py="$lab/.venv/bin/python"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    echo "OFFICIAL_EVAL_START $(date -Iseconds)"
    "$py" -u eval_yolo_official.py --weights "$official" --split "$VOC_PILOT/run/split.json" \
        --data /workspace/test_3/VOCdataset --prior-ledger "$VOC_PILOT/run/full1258/eval_full.jsonl.gz" \
        --finetuned-ledger "$PWD/run/final/yolo26_teacher.jsonl.gz" \
        --truth-ledger "$VOC_PILOT/selective_v1/run/score/A0_truth.jsonl.gz" \
        --metric-code "$VOC_PROJECT/基线（不包括权重）/_train/metrics.py" --device 0 --batch 4 --output "$out"
    printf '%s  %s\n' "$weight_sha" "$official" | sha256sum -c -
    "$py" - "$out" "$VOC_PILOT/run/split.json" "$official" "$weight_sha" <<'PY'
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zipfile

out, split, weight = (Path(arg) for arg in sys.argv[1:4])
with gzip.open(out / "yolo26_official_predictions.jsonl.gz", "rt", encoding="utf-8") as ledger:
    ids = [json.loads(line)["id"] for line in ledger]
assert len(set(ids)) == 315 and ids == json.loads(split.read_bytes())["validation"]
result = out / "yolo26_official_summary.json"
summary = json.loads(result.read_bytes())
receipt = {"weights": str(weight), "weights_sha256": sys.argv[4], "weights_bytes": weight.stat().st_size,
           "validation_images": len(ids), "training_steps": 0, "summary_sha256": hashlib.sha256(result.read_bytes()).hexdigest()}
receipt_path = out / "yolo26_official_completion.json"
receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
files = [result, out / "yolo26_official_instances.csv", out / "YOLO26l官方权重验证.md", receipt_path]
archive = out / "yolo26_official_brief.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, path.name)
data = archive.read_bytes()
encoded = base64.b64encode(data).decode()
transfer = out / "yolo26_official_transfer.txt"
transfer.with_suffix(".partial").write_text("\n".join(
    f"{idx//3000:04d} {encoded[idx:idx+3000]}" for idx in range(0, len(encoded), 3000)))
transfer.with_suffix(".partial").replace(transfer)
print("OFFICIAL_EVAL_COMPLETE", len(data), hashlib.sha256(data).hexdigest(),
      {key: summary["models"][key]["map50"] for key in ("official_coco80", "official_voc20", "finetuned")}, flush=True)
PY
    echo "OFFICIAL_EVAL_END $(date -Iseconds)"
) 8>"$out/eval.lock" 9>"$PWD/run/run.lock"
