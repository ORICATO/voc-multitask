"""Verify the official YOLO26l KD run and package its compact result receipts."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

OFFICIAL_SHA = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
ARMS = ("A0_truth", "A0_yolo_kd")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def ids_hash(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def ledger(run, name, size, expected_hash):
    path = run / name
    with gzip.open(path, "rt", encoding="utf-8") as source:
        ids = [json.loads(line)["id"] for line in source]
    require(len(ids) == len(set(ids)) == size and ids_hash(ids) == expected_hash,
            f"Wrong image IDs or order in {path}")
    return sha(path)


def finish(run):
    state = read(run / "state.json")
    status = state["status"]
    require(status in ("complete", "no_signal"), f"Run has no terminal results: {status}")
    cache = read(run / "teacher_cache.json")
    cache_digest = ledger(run, "teacher_cache.jsonl.gz", 1258, TRAIN_SHA)
    require(cache["source"]["teacher_sha256"] == OFFICIAL_SHA
            and cache["ledger_sha256"] == cache_digest
            and cache["stats"]["images"] == 1258 and cache["stats"]["gt"] == 2620,
            "Teacher-cache receipt lost provenance or training coverage")
    receipt = {"status": status, "teacher_sha256": OFFICIAL_SHA, "teacher_training_steps": 0,
               "teacher_cache_sha256": cache_digest, "training_images": 1258}
    names = ["state.json", "teacher_cache.json", "A0_cache.json"]

    if status == "complete":
        history = read(run / "training_history.json")
        proof = read(run / "frozen_proof.json")
        result = run / "yolo26_kd_summary.json"
        summary = read(result)
        require((summary["images"], summary["instances"], summary["tiny"], summary["crowded"])
                == (315, 676, 53, 164), "Wrong score coverage")
        checkpoints = {}
        for arm in ARMS:
            rows = history[arm]
            require([row["epoch"] for row in rows] == list(range(1, 7))
                    and all(row["images"] == 1258 and row["optimizer_steps"] == 158 for row in rows),
                    f"Wrong round or update count for {arm}")
            scored = summary["arms"][arm]
            weight = run / "checkpoints" / f"{arm}.pth"
            weight_sha = sha(weight)
            changed = proof[arm]["changed_tensors"]
            require(changed and all(key.startswith("heads.detection.") and key != "heads.detection.scales"
                                    for key in changed)
                    and proof[arm]["checkpoint_sha256"] == scored["checkpoint_sha256"] == weight_sha,
                    f"Frozen tensor or checkpoint mismatch for {arm}")
            checkpoints[arm] = {"path": str(weight), "sha256": weight_sha, "size_bytes": weight.stat().st_size,
                                "optimizer_steps": sum(row["optimizer_steps"] for row in rows)}
        for truth, kd in zip(*(history[arm] for arm in ARMS), strict=True):
            require(truth["plan_sha256"] == kd["plan_sha256"], "Paired epoch order or flipping differs")
        signals = {kind: sum(row["counts"].get(kind, 0) for row in history["A0_yolo_kd"])
                   for kind in ("kd_cls_points", "kd_box_points")}
        require(sum(signals.values()) > 0, "Training recorded no actual YOLO distillation points")
        for arm in ("A0_base", *ARMS):
            prediction_sha = ledger(run, f"score/{arm}.jsonl.gz", 315, VAL_SHA)
            require(summary["arms"][arm]["ledger_sha256"] == prediction_sha,
                    f"Score-receipt ledger mismatch for {arm}")
        names.extend(["training_config.json", "training_history.json", "frozen_proof.json",
                      "yolo26_kd_summary.json", "yolo26_kd_instances.csv", "yolo26_kd_fp.csv",
                      "YOLO26l教师蒸馏对照.md"])
        receipt.update(validation_images=315, validation_instances=676, student_epochs=6,
                       checkpoints=checkpoints, actual_kd_points=signals,
                       summary_sha256=sha(result), verdict=summary["success"]["A0"]["status"])

    receipt_path = run / "yolo26_kd_completion.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    names.append(receipt_path.name)
    archive = run / "yolo26_kd_brief.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for name in names:
            out.write(run / name, name)
    data = archive.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    transfer = run / "yolo26_kd_transfer.txt"
    partial = transfer.with_suffix(".partial")
    partial.write_text("\n".join(f"{i // 3000:04d} {encoded[i:i+3000]}" for i in range(0, len(encoded), 3000)),
                       encoding="ascii")
    partial.replace(transfer)
    print("YOLO26_KD_ARCHIVE", status, len(data), hashlib.sha256(data).hexdigest(),
          receipt.get("verdict"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    finish(cli.parse_args().run)
