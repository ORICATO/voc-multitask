"""Replay the clean validation set and compare ground-truth contour-band recall."""
import gzip
import json
from pathlib import Path

import numpy as np
import torch

import run_wsp as run


CLASSES = {2: "bicycle", 9: "chair", 16: "pottedplant"}
RADIUS = 5


def contour_band(foreground, radius=RADIUS):
    """Foreground centres <=radius Euclidean pixels from an in-image non-class centre."""
    h, w = foreground.shape
    pad = np.pad(foreground, radius, mode="edge")
    eroded = foreground.copy()
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if 0 < dx*dx + dy*dy <= radius*radius:
                y, x = radius+dy, radius+dx
                eroded &= pad[y:y+h, x:x+w]
    return foreground & ~eroded


def compare_masks(gt, prediction):
    result = {}
    for cls, name in CLASSES.items():
        fg = gt == cls
        if fg.any():
            band = contour_band(fg)
            correct = prediction == cls
            result[name] = np.packbits(correct[band]), int(band.sum()), int(np.count_nonzero(correct & fg)), int(fg.sum())
    return result


def load_ledger(name, ids):
    folder = run.HERE / "评估"
    evidence = folder / f"{name}_clean.jsonl.gz"
    digest = run.sha(evidence)
    if json.loads((folder/f"{name}_clean.json").read_bytes())["evidence_sha256"] != digest:
        raise ValueError(f"Evidence file hash mismatch: {evidence}")
    cm = {}
    with gzip.open(evidence, "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            idx, counts = row["cm"]
            dense = np.zeros(441, dtype=np.int64)
            dense[idx] = counts
            cm[row["id"]] = dense.reshape(21,21)
    if list(cm) != ids:
        raise ValueError(f"Unexpected image IDs/order in {evidence}")
    return cm, digest


@torch.inference_mode()
def replay(model, cfg, dataset, ledger):
    results, mismatches = {}, {}
    for start in range(0, len(dataset), 6):
        batch = [dataset[i] for i in range(start, min(start+6, len(dataset)))]
        geos = [s["geometry"] for s in batch]
        images = torch.stack([run.transform(s, "clean") for s in batch]).cuda()
        out = model(images, geos)
        predictions = model.heads.predict(out, geos, class_threshold=cfg["class_threshold"],
                score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
        for i, (sample, raw) in enumerate(zip(batch, predictions)):
            obj = run.apply_selected(raw, out["segmentation"][i], geos[i], run.RULE)
            pred = obj["mask"].cpu().numpy()
            gt = sample["original_mask"].numpy()
            iid = sample["image_id"]
            cm = run.confusion_matrix([pred], [gt])
            diff = cm-ledger[iid]
            if diff.any():
                mismatches[iid] = int(np.abs(diff).sum()//2)
            results[iid] = compare_masks(gt, pred)
    return results, dict(images_checked=len(results), mismatch_count=len(mismatches),
                         half_l1_matrix_discrepancy=sum(mismatches.values()), by_image=mismatches)


def summarize(base, edited):
    rows = []
    for iid, classes in base.items():
        assert set(classes) == set(edited[iid])
        for name, (b, n, all_base, area) in classes.items():
            e, n2, all_edited, area2 = edited[iid][name]
            assert n == n2 and area == area2
            b = np.unpackbits(b, count=n).astype(bool)
            e = np.unpackbits(e, count=n).astype(bool)
            baseline, changed = int(b.sum()), int(e.sum())
            rows.append(dict(id=iid, label=name, band_pixels=n, baseline_hits=baseline,
                             small_thin_hits=changed, net=changed-baseline,
                             gained=int((~b&e).sum()), lost=int((b&~e).sum()),
                             interior_pixels=area-n, interior_baseline_hits=all_base-baseline,
                             interior_small_thin_hits=all_edited-changed))
    tables = {}
    for label in [*CLASSES.values(), "pooled_three_classes"]:
        group = [r for r in rows if r["label"] == label or label == "pooled_three_classes"]
        counts = {key:sum(int(row[key]) for row in group) for key in rows[0] if key not in ("id","label")}
        n = counts["band_pixels"]
        counts["baseline_recall_pct"] = 100*counts["baseline_hits"]/n
        counts["small_thin_recall_pct"] = 100*counts["small_thin_hits"]/n
        counts["recall_delta_pp"] = 100*counts["net"]/n
        counts["images_with_class"] = len({row["id"] for row in group})
        counts["image_class_pairs"] = len(group)
        tables[label] = counts
    best = sorted((r for r in rows if r["net"]>0),key=lambda r:(-r["net"],r["id"]))[:4]
    worst = sorted((r for r in rows if r["net"]<0),key=lambda r:(r["net"],r["id"]))[:4]
    return dict(summary=tables, examples_largest_gain=best, examples_largest_loss=worst,
                per_image_class=rows)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rules_hash = run.sha(run.RULE_PATH/"overall_rules.py")
    if rules_hash != "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b":
        raise ValueError("Joint inference code has changed")
    if run.sha(run.SOURCE) != run.EXPECTED_SHA:
        raise ValueError("Source checkpoint hash mismatch")
    base = run.load_checkpoint(run.SOURCE)
    cfg = base["args"]
    train, ids = run.split_ids(run.DATA, cfg["seed"], cfg["train_ratio"])
    assert len(ids)==315 and len(set(ids))==315 and set(ids).isdisjoint(train)
    val_file = next(run.PROJECT.glob("*Cloud Studio*"))/"val_ids.txt"
    assert ids == val_file.read_text().split()
    ds = run.VOCMultiTask(run.DATA, ids, False, canvas=cfg["canvas"], with_original=True)
    model = run.checked_model(base["model"])
    del base
    all_results, verification = {}, {}
    for name in ("baseline", "small_thin"):
        ledger, ledger_sha = load_ledger(name, ids)
        checkpoint_sha = run.EXPECTED_SHA
        if name != "baseline":
            path = run.HERE/"权重"/f"{name}.pth"
            checkpoint_sha = run.sha(path)
            metadata = json.loads(path.with_suffix(".json").read_bytes())
            assert metadata["sha256"] == checkpoint_sha and metadata["base_sha256"] == run.EXPECTED_SHA
            model.load_state_dict(run.load_checkpoint(path)["model"], strict=True)
        all_results[name], checks = replay(model, cfg, ds, ledger)
        verification[name] = dict(**checks, ledger_sha256=ledger_sha, checkpoint_sha256=checkpoint_sha)
        print(name, checks["images_checked"], "matrices compared;", checks["mismatch_count"], "differ", flush=True)
    results = summarize(all_results["baseline"], all_results["small_thin"])
    results.update(images=len(ids), classes=CLASSES, radius_px=RADIUS, distance="Euclidean, native resolution",
                   policy="GT class pixels within 5 pixels of an in-frame non-class pixel centre; GT 255 and other labels are non-class, and GT 255 is never scored. Pixels beyond the image are excluded. Recall is pooled over true band pixels.",
                   examples_selection="Rank image-class pairs by net change in correctly labelled band pixels.",
                   inference_rule=run.RULE, rules_sha256=rules_hash, ledger_verification=verification)
    run.save_json(Path(__file__).with_name("boundary.json"), results)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
