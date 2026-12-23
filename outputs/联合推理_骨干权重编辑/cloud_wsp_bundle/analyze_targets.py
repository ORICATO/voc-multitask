"""Pair clean evaluation records and audit predefined error groups for each edit."""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

VOC = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog "
       "horse motorbike person pottedplant sheep sofa train tvmonitor").split()
PAIRS = (("chair", "sofa"), ("cat", "dog"), ("cow", "sheep"))
PAIR_INDICES = [(VOC.index(a), VOC.index(b)) for a, b in PAIRS]
HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VOC_PROJECT", Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))


def read_rows(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["id"] in rows:
                raise ValueError(f"Repeated ID {r['id']} in {path}")
            indices, counts = r["cm"]
            dense = np.zeros(441, dtype=np.int64)
            dense[indices] = counts
            r["cm"] = dense.reshape(21, 21)
            r.pop("pred")
            rows[r["id"]] = r
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def groups(baseline, mask_root):
    result = {}
    for image_id, r in baseline.items():
        with Image.open(mask_root / f"{image_id}.png") as image:
            mask = np.asarray(image)
            size = mask.size
            gt_pixels = np.bincount(mask.ravel(), minlength=256)[:21]
        np.testing.assert_array_equal(gt_pixels, r["cm"].sum(1))
        classes = np.asarray(r["gt"]["labels"])
        boxes = np.asarray(r["gt"]["boxes"]).reshape(-1, 4)
        areas = (boxes[:, 2:] - boxes[:, :2]).prod(1)
        small = []
        for c in np.flatnonzero(np.array(r["y"]) == 1):
            sizes = areas[classes == c + 1]
            if sizes.size and sizes.max() < 0.05 * size:
                small.append(int(c))
        tiny_seg = np.flatnonzero((gt_pixels[1:] > 0) & (gt_pixels[1:] < 0.01 * gt_pixels.sum())) + 1
        result[image_id] = (small, tiny_seg.tolist())
    return result


def collect(rows, baseline, selected):
    if rows.keys() != baseline.keys():
        raise ValueError("Archive and baseline have different image IDs")
    confusion = np.zeros((len(PAIRS), 2), dtype=np.int64)
    class_errors = np.zeros((20, 2), dtype=np.int64)
    decisions, ious, pair_pixels, detection = {}, {}, {}, {}
    for image_id, r in rows.items():
        source = baseline[image_id]
        if r["y"] != source["y"] or r["gt"] != source["gt"]:
            raise ValueError(f"Targets differ for {image_id}")
        cm = r["cm"]
        np.testing.assert_array_equal(cm.sum(1), source["cm"].sum(1))
        small, tiny = selected[image_id]
        y = np.asarray(r["y"])
        pred = np.asarray(r["cls"], dtype=bool)
        class_errors[:, 0] += (y == -1) & pred
        class_errors[:, 1] += (y == 1) & ~pred
        for n, (a, b) in enumerate(PAIR_INDICES):
            conf = [int(cm[a + 1, b + 1]), int(cm[b + 1, a + 1])]
            confusion[n] += conf
            pair_pixels[(image_id, n)] = sum(conf)
        for c in small:
            decisions[(image_id, c)] = bool(pred[c])
        assert r["small_cls"] == [int(pred[small].sum()), len(small)]
        for k in tiny:
            ious[(image_id, k - 1)] = float(cm[k, k] / (cm[k].sum() + cm[:, k].sum() - cm[k, k]))
        for field in ("crowd_detect", "tiny_detect"):
            assert r[field][1] == source[field][1]
            detection.setdefault(field, np.zeros(2, dtype=np.int64))[:] += r[field]
    return {"pixel_pairs": confusion, "class_errors": class_errors, "small": decisions,
            "iou": ious, "per_image_pair": pair_pixels, "detection": detection}


def extremes(rows):
    """Largest decrease and increase. Omit a side when there was no change in it."""
    if not rows:
        return {}
    ordered = sorted(rows, key=lambda r: (r["change"], r["id"], r["class"]))
    return {sign: row for sign, row, applies in (
        ("decrease", ordered[0], ordered[0]["change"] < 0),
        ("increase", ordered[-1], ordered[-1]["change"] > 0)) if applies}


def compare(base, now):
    pairs, cls, small = {}, {}, {}
    total = now["pixel_pairs"]
    for n, (a, b) in enumerate(PAIRS):
        pairs[f"{a}/{b}"] = dict(forward=int(total[n, 0]), reverse=int(total[n, 1]),
                                   sum=int(total[n].sum()), change=int((total[n] - base["pixel_pairs"][n]).sum()))
        for c in (a, b):
            k = VOC.index(c)
            fp, fn = now["class_errors"][k].tolist()
            dfp, dfn = (now["class_errors"][k] - base["class_errors"][k]).tolist()
            cls[c] = {"fp": fp, "fn": fn, "delta_fp": dfp, "delta_fn": dfn}
    for group in ("all", "pottedplant", "bottle"):
        keys = sorted(k for k in now["small"] if group == "all" or VOC[k[1]] == group)
        gain = [k for k in keys if now["small"][k] and not base["small"][k]]
        loss = [k for k in keys if base["small"][k] and not now["small"][k]]
        small[group] = {"hit": sum(now["small"][k] for k in keys), "n": len(keys),
                        "gained": len(gain), "lost": len(loss)}
        if group == "all":
            for label, changed in (("gained_examples", gain), ("lost_examples", loss)):
                small[group][label] = [[i, VOC[c]] for i, c in changed[:2]]
    ious = now["iou"]
    seg_examples = [{"id": i, "class": VOC[c], "before": round(base["iou"][i, c], 6),
                     "after": round(q, 6), "change": round(q - base["iou"][i, c], 6)}
                    for (i, c), q in ious.items()]
    iou_mean = 100 * sum(ious.values()) / len(ious)
    ref_mean = 100 * sum(base["iou"].values()) / len(ious)
    pix_examples = [{"id": i, "class": "/".join(PAIRS[p]), "before": base["per_image_pair"][i, p],
                     "after": v, "change": v - base["per_image_pair"][i, p]}
                    for (i, p), v in now["per_image_pair"].items() if v != base["per_image_pair"][i, p]]
    det = {k: {"hit": int(v[0]), "n": int(v[1]), "change": int(v[0] - base["detection"][k][0])}
           for k, v in now["detection"].items()}
    return {"pixel_confusion": pairs, "classification": cls, "small_classification": small,
            "small_segmentation": {"mean_iou_pct": round(iou_mean, 6), "n": len(ious),
                                   "change_pp": round(iou_mean - ref_mean, 6), "examples": extremes(seg_examples)},
            "detection": det, "pair_pixel_examples": extremes(pix_examples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=HERE / "评估")
    parser.add_argument("--mask-dir", type=Path, default=PROJECT / "VOCdataset/trainval/trainval_segmentations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = args.eval_dir / "baseline_clean.jsonl.gz"
    baseline = read_rows(source)
    selected = groups(baseline, args.mask_dir)
    ref = collect(baseline, baseline, selected)
    report = {"images": len(baseline), "definitions": {
        "pixel_confusion": "A/B: forward=ground truth A predicted B; reverse=ground truth B predicted A.",
        "classification": "Official +1/-1 image-class labels, excluding difficult (0).",
        "small_classification": "Each image-class with positive official label and largest same-class box <5% image area.",
        "small_segmentation": "Unweighted image-class IoU for foreground GT between 0 and 1% of nonvoid pixels. No spatial boundary metric.",
        "detection": "Score >=0.5, IoU >=0.5. crowded: another GT box covers >=50% of target area; tiny: GT area <1% original image.",
        "examples": "Classification examples sorted by ID. Segmentation and paired confusion examples show largest change per direction.",
    }, "baseline": compare(ref, ref), "edits": {}}
    for path in sorted(args.eval_dir.glob("*_clean.jsonl.gz")):
        if path != source:
            name = path.name.removesuffix("_clean.jsonl.gz")
            report["edits"][name] = compare(ref, collect(read_rows(path), baseline, selected))
    out = args.output or args.eval_dir / "targets.json"
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(out)
    print(f"Audited {len(baseline)} images, {len(report['edits'])} edits -> {out}")


if __name__ == "__main__":
    main()
