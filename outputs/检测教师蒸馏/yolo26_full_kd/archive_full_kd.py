"""Verify the full-target KD comparison and package its result receipts."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import zipfile

from archive_yolo_kd import OFFICIAL_SHA, TRAIN_SHA, VAL_SHA, ledger, read, require, sha

TRUTH = "A0_c3_truth"
KD = "A0_c3_full_yolo"
C3 = "backbone.stages.1.blocks.2."
MAIN_FILES = ("state.json", "A0_full_cache.json", "training_config.json", "training_history.json",
              "frozen_proof.json", "full_kd_summary.json", "full_kd_instances.csv",
              "full_kd_fp.csv", "全目标YOLO26l蒸馏对照.md")


def verify(run):
    state = read(run / "state.json")
    require(state["status"] == "complete", f"Run not complete: {state['status']}")
    cache = read(run / "A0_full_cache.json")
    cache_sha = ledger(run, "A0_full_cache.jsonl.gz", 1258, TRAIN_SHA)
    require(cache_sha == cache["ledger_sha256"] and cache["stats"]["target_gt"] == 2620,
            "Full-target cache digest or object coverage mismatch")
    result = run / "full_kd_summary.json"
    summary = read(result)
    require((summary["images"], summary["instances"], summary["tiny"], summary["crowded"])
            == (315, 676, 53, 164), "Wrong final score coverage")
    proof = read(run / "frozen_proof.json")
    history = read(run / "training_history.json")
    config = read(run / "training_config.json")
    require(config["epochs"] == 6 and config["effective_batch"] == 8,
            "The locked training protocol differs from six equal epochs")

    checkpoints = {}
    for arm in (TRUTH, KD):
        rows = history[arm]
        require([r["epoch"] for r in rows] == list(range(1, 7))
                and all((r["images"], r["optimizer_steps"]) == (1258, 158) for r in rows),
                f"Wrong training coverage or update count for {arm}")
        proof_row = proof[arm]
        changed = proof_row["changed_tensors"]
        det = {k for k in changed if k.startswith("heads.detection.") and k != "heads.detection.scales"}
        trunk = {k for k in changed if k.startswith(C3)}
        weight = run / "checkpoints" / f"{arm}.pth"
        digest = sha(weight)
        require(det and 0 < len(trunk) <= 10 and len(set(changed)) == len(det) + len(trunk)
                and proof_row["scales_unchanged"] is True and proof_row["all_parameters_and_buffers_checked"] is True,
                f"Parameter freeze proof failed for {arm}")
        require(digest == proof_row["checkpoint_sha256"] == summary["arms"][arm]["checkpoint_sha256"],
                f"Scored checkpoint digest differs for {arm}")
        checkpoints[arm] = {"path": str(weight), "sha256": digest, "size_bytes": weight.stat().st_size,
                            "optimizer_steps": sum(r["optimizer_steps"] for r in rows),
                            "changed_trunk_tensors": len(trunk), "changed_detection_tensors": len(det)}
    for truth, kd in zip(history[TRUTH], history[KD], strict=True):
        require(truth["plan_sha256"] == kd["plan_sha256"], "Training order or flipping differed")
    points = {k: sum(row["counts"].get(k, 0) for row in history[KD])
              for k in ("kd_cls_points", "kd_box_points")}
    require(any(v > 0 for v in points.values()), "Training recorded no actual YOLO distillation points")
    for arm in ("A0_base", TRUTH, KD):
        digest = ledger(run, f"score/{arm}.jsonl.gz", 315, VAL_SHA)
        require(digest == summary["arms"][arm]["ledger_sha256"], f"Prediction digest differs for {arm}")
    require(summary["status"] == summary["success"]["A0"]["status"] in ("pass", "fail"),
            "Inconsistent aggregate decision")
    return {"status": "complete", "verdict": summary["status"], "teacher_sha256": OFFICIAL_SHA,
            "teacher_training_steps": 0, "training_images": 1258, "validation_images": 315,
            "validation_instances": 676, "student_epochs": 6, "full_cache_sha256": cache_sha,
            "checkpoints": checkpoints, "actual_kd_points": points, "summary_sha256": sha(result)}


def finish(run):
    receipt = verify(run)
    receipt_path = run / "full_kd_completion.json"
    partial_receipt = receipt_path.with_suffix(".partial")
    partial_receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial_receipt.replace(receipt_path)
    archive = run / "full_kd_brief.zip"
    tmp = archive.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
        for name in (*MAIN_FILES, receipt_path.name):
            out.write(run / name, name)
    tmp.replace(archive)
    data = archive.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    transfer = run / "full_kd_transfer.txt"
    partial = transfer.with_suffix(".partial")
    partial.write_text("\n".join(f"{i // 3000:04d} {encoded[i:i+3000]}" for i in range(0, len(encoded), 3000)),
                       encoding="ascii")
    partial.replace(transfer)
    print("FULL_KD_ARCHIVE", len(data), hashlib.sha256(data).hexdigest(), receipt["verdict"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    finish(cli.parse_args().run)
