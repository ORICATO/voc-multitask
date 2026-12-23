"""Summarize original epoch-21 dev predictions without accessing the holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def ious(boxes, targets):
    a = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
    b = np.maximum(0, targets[:, 2:] - targets[:, :2]).prod(1)
    dims = np.minimum(boxes[:, None, 2:], targets[:, 2:]) - np.maximum(boxes[:, None, :2], targets[:, :2])
    overlap = np.maximum(0, dims).prod(2)
    return overlap / np.maximum(1e-10, a[:, None] + b - overlap)


def summarize(units):
    return {
        "positive": len(units),
        "native_miss": sum(u["native_miss"] for u in units),
        "joint_miss": sum(u["joint_miss"] for u in units),
        "native_miss_localized_at_040": sum(u["native_miss"] and u["matched_score"] >= .40 for u in units),
        "native_miss_localized_at_050": sum(u["native_miss"] and u["matched_score"] >= .50 for u in units),
        "joint_miss_localized_at_040": sum(u["joint_miss"] and u["matched_score"] >= .40 for u in units),
    }


def segmentation(mats, classes):
    m = np.sum(mats, axis=0)
    result = {
        "bg_to_foreground": int(m[0, 1:].sum()),
        "foreground_to_bg": int(m[1:, 0].sum()),
        "foreground_to_wrong_foreground": int(m[1:, 1:].sum() - m[1:, 1:].trace()),
        "total_true_foreground": int(m[1:, :].sum()),
        "total_true_background": int(m[0, :].sum()),
        "classes": {}
    }
    for i, c in enumerate(classes, start=1):
        result["classes"][c] = {"true_to_bg": int(m[i, 0]), "bg_to_pred": int(m[0, i]),
                                "true_class": int(m[i].sum()), "correct": int(m[i, i])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    previous = args.project / "三任务综合优化_单次前向/权重编程消融实验/output"
    protocol = json.loads((previous / "protocol.json").read_bytes())
    classes = protocol["classes"]
    rows = [json.loads(line) for line in (previous / "original_dev.jsonl").read_bytes().splitlines()]
    assert [r["id"] for r in rows] == protocol["dev_ids"] and len(rows) == 157
    names = ("<5%", "5-20%", ">=20%")
    units, metrics, samples = [], {"identity": [], "image_and_box": []}, []
    positives = 0
    ignored = 0
    for r in rows:
        with Image.open(args.project / "VOCdataset/trainval/trainval_images" / (r["id"] + ".jpg")) as image:
            w, h = image.size
        boxes, truth = (np.array(r[k], dtype=float).reshape(-1, 4) for k in ("boxes", "gt_boxes"))
        ct, cp = np.array(r["gt_classes"]), np.array(r["box_classes"])
        for i, label in enumerate(r["class_labels"]):
            ignored += int(label == 0)
            if label != 1:
                continue
            positives += 1
            gt = truth[ct == i + 1]
            if not len(gt):
                continue
            sel = cp == i + 1
            det = boxes[sel]
            scores = np.asarray(r["det"]["identity"])[sel]
            matched = scores[ious(det, gt).max(1) >= .5]
            frac = float((gt[:, 2:] - gt[:, :2]).prod(1).max() / (w*h))
            u = dict(id=r["id"], cls=classes[i], area_fraction=frac,
                     bin=names[0 if frac < .05 else 1 if frac < .2 else 2],
                     native_miss=not r["cls"]["native"][i], joint_miss=not r["cls"]["box_and_mask"][i],
                     class_probability=r["class_probabilities"][i], matched_score=float(matched.max(initial=0.)))
            units.append(u)
            if u["native_miss"]:
                samples.append(u)
        for k, mats in metrics.items():
            idx, count = r["seg"][k]
            mat = np.zeros(441, np.int64)
            mat[idx] = count
            mats.append(mat.reshape(21, 21))
    out = {"split": "dev only", "n_images": len(rows), "total_positive_labels": positives,
           "ignored_labels": ignored, "negative_labels": 20 * len(rows) - positives - ignored,
           "positive_labels_without_box": positives - len(units), "overall": summarize(units),
           "by_size": {name: summarize([u for u in units if u["bin"] == name]) for name in names},
           "by_class": {c: {n: summarize([u for u in units if u["cls"] == c and u["bin"] == n])
                            for n in names} for c in classes},
           "segmentation": {k: segmentation(m, classes) for k, m in metrics.items()},
           "missed_pairs": samples,
           "size_definition": "Largest same-class labeled box occupies the fraction of original image area.",
           "localized_definition": "At least one same-class native predicted box with IoU >= 0.50 and stated raw score."}
    args.destination.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out["overall"], out["by_size"])
    print("class coverage for native FN with localized score>=0.40",sorted({u["cls"] for u in samples if u["matched_score"] >= .40}))
    print("examples", [(u["id"], u["cls"], round(u["area_fraction"],3),round(u["class_probability"],3),round(u["matched_score"],3)) for u in samples if u["matched_score"]>=.5][:6])
    for k,s in out["segmentation"].items():
        print(k,{a:b for a,b in s.items() if a!="classes"}, sum(v["true_to_bg"] > v["bg_to_pred"] for v in s["classes"].values()))


if __name__ == "__main__":
    main()
