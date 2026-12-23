"""Verify the frozen training audit against the original VOC annotations (CPU only)."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image


CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
           "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
           "pottedplant", "sheep", "sofa", "train", "tvmonitor")


def verify(test, message):
    if not test:
        raise ValueError(message)


def intflag(value):
    if value in ("True", "true"):
        return 1
    if value in ("False", "false"):
        return 0
    return int(value)


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=0.000002)


def read_groups(path, allowed):
    by_id = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            image_id = row["image_id"]
            verify(image_id in allowed, f"unexpected image {image_id} in {path.name}")
            by_id[image_id].append(row)
    return by_id


def load_labels(base):
    result = {}
    for name in CLASSES:
        with (base / "trainval_classification" / f"{name}_trainval.txt").open() as f:
            result[name] = {parts[0]: int(parts[1]) for line in f if (parts := line.split())}
    return result


def read_xml(base, image_id):
    root = ET.parse(base / "trainval_annotations" / f"{image_id}.xml")
    w, h = (int(root.findtext(f"size/{s}")) for s in ("width", "height"))
    boxes = []
    for obj in root.findall("object"):
        x1, y1, x2, y2 = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((obj.findtext("name"), max(0, x1-1), max(0, y1-1), min(w, x2), min(h, y2)))
    return w, h, boxes


def check_row_counts(row, expected):
    observed = [int(row[k]) for k in ("bg_px", "correct_px", "wrong_fg_px")]
    verify(all(v >= 0 for v in observed) and sum(observed) == expected
           and int(row["gt_px"]) == expected, f"pixel counts: {row}")
    return observed


def class_rows(rows):
    result = {r["class_name"]:r for r in rows}
    verify(len(rows) == len(result) == len(CLASSES) and set(result) == set(CLASSES),
           f"duplicate or missing label {rows[:1]}")
    return result


def object_rows(rows, n):
    result = {int(r["box_index"]):r for r in rows}
    verify(len(rows) == n and set(result) == set(range(n)), f"object indices {rows[:1]}")
    return result


def area(row_value, expected):
    if expected == 0 and row_value in ("", "None", "nan"):
        return
    verify(close(row_value, expected), f"GT box area {row_value} vs {expected}")


def check_detection(row, gt):
    observed = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    verify(np.allclose(observed, gt, rtol=0, atol=0.0002), f"XML coordinates {row}")
    best = float(row["best_same_iou"])
    matched = row["matched_iou"]
    expected = ("matched" if matched else "competition" if best >= .5 else
                "localization" if best >= .1 else "uncovered")
    verify(0 <= best <= 1.000001 and 0 <= float(row["best_other_iou"]) <= 1.000001
           and expected == row["status"], f"IoU or status: {row}")
    if matched:
        verify(.5 <= float(matched) <= best + 1e-6, f"invalid matched IoU: {row}")
    if best < .1:
        verify(not row["ref_iou"] and not row["ref_score"], f"orphan reference: {row}")
        return
    verify(close(row["ref_iou"], matched or best), f"wrong box reference: {row}")
    left, top, right, bottom = (float(row[s]) for s in ("edge_l","edge_t","edge_r","edge_b"))
    # Normalize GT coordinates to (0,0,1,1) and recover the reference box in that space.
    x2, y2 = 1+right, 1+bottom
    width, height = x2-left, y2-top
    intersection = max(0, min(1,x2)-max(0,left)) * max(0, min(1,y2)-max(0,top))
    iou = intersection / (1 + width*height - intersection)
    estimated = [iou, (left+right)/2, (top+bottom)/2, math.log(width), math.log(height)]
    stored = [float(row[s]) for s in ("ref_iou", "dx", "dy", "log_w", "log_h")]
    verify(np.allclose(estimated, stored, rtol=1e-5, atol=2e-6), f"box residuals or IoU: {row}")


def verify_analysis(path, raw):
    with path.open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    aggregate = defaultdict(Counter)
    for kind in ("cls", "det", "seg"):
        for image_id, rows in raw[kind].items():
            fold = "AB"[hashlib.sha256(image_id.encode()).digest()[0] % 2]
            for row in rows:
                if kind == "cls" and int(row["label"]) != 1:
                    continue
                a = row["max_box_frac" if kind == "cls" else "area_frac"]
                area_bin = "missing" if not a else "small" if float(a) < .05 else "medium" if float(a) < .2 else "large"
                if kind == "cls":
                    val = {"cls_positive":1, "cls_misses":intflag(row["miss"])}
                elif kind == "det":
                    val = {"det_objects":1, f'det_{row["status"]}':1}
                else:
                    val = {"seg_px":int(row["gt_px"]), "seg_bg_px":int(row["bg_px"])}
                for split in ("full", fold):
                    for name in (row["class_name"], "ALL"):
                        for k in (area_bin, "all"):
                            aggregate[split, name, k].update(val)
    distinct = set()
    columns = ("cls_positive", "cls_misses", "det_objects", "det_matched", "det_competition",
               "det_localization", "det_uncovered", "seg_px", "seg_bg_px")
    for row in table:
        key = (row["split"],row["class_name"],row["area"])
        verify(key not in distinct, f"duplicate summary: {key}")
        distinct.add(key)
        cnt = aggregate[key]
        verify(all(int(row[col]) == cnt[col] for col in columns), f"summary counts: {key}")
        for n,d,r in [("cls_misses","cls_positive","classification_miss_pct"),
                      ("det_localization","det_objects","localization_pct"),
                      ("seg_bg_px","seg_px","seg_bg_pct")]:
            verify((not row[r] if cnt[d] == 0 else close(row[r],100*cnt[n]/cnt[d])), f"summary %: {key}, {r}")
    verify(len(distinct) == 3*21*5 and all(k in distinct for k in aggregate), "summary row coverage")
    return len(distinct)


def verify_run(data, out, class_threshold=0.5):
    ids = sorted((data / "split_trainval.txt").read_text(encoding="utf-8-sig").split())
    random.Random(42).shuffle(ids)
    train = ids[:round(len(ids)*0.8)]
    allowed = set(train)
    verify(len(allowed) == len(train) == 1258 and len(set(ids)) == 1573, "training split")
    raw = {name:read_groups(out / f"{name}.csv", allowed)
           for name in ("cls", "det", "seg", "seg_image")}
    for name in ("cls", "seg_image"):
        verify(set(raw[name]) == allowed, f"incomplete {name}")
    base = data / "trainval"
    labels = load_labels(base)
    counts = Counter()
    for image_id in train:
        w, h, boxes = read_xml(base, image_id)
        with Image.open(base / "trainval_segmentations" / f"{image_id}.png") as image:
            mask = np.array(image)
        verify(mask.shape == (h, w), f"mask and XML dimensions: {image_id}")
        hist = np.bincount(mask.ravel(), minlength=256)
        classes = class_rows(raw["cls"][image_id])
        seg_images = class_rows(raw["seg_image"][image_id])
        detection = object_rows(raw["det"].get(image_id, []), len(boxes))
        seg_objects = object_rows(raw["seg"].get(image_id, []), len(boxes))
        grouped = defaultdict(list)
        for k, (name, x1, y1, x2, y2) in enumerate(boxes):
            fraction = (x2-x1)*(y2-y1)/(w*h)
            for record in (detection[k], seg_objects[k]):
                verify(record["class_name"] == name, f"GT class {image_id} box {k}")
                area(record["area_frac"], fraction)
            check_detection(detection[k], (x1,y1,x2,y2))
            counts["det_" + detection[k]["status"]] += 1
            grouped[name].append((k, x1, y1, x2, y2, fraction))
        counts["boxes"] += len(boxes)
        reverse_total = 0
        for index, name in enumerate(CLASSES, start=1):
            cls = classes[name]
            row = seg_images[name]
            label = labels[name][image_id]
            pred = intflag(cls["pred"])
            verify(int(cls["label"]) == label and intflag(cls["miss"]) == (label == 1 and not pred),
                   f"class labels {image_id} {name}")
            prob = float(cls["prob"])
            verify(0 <= prob <= 1 and pred == (prob >= class_threshold), f"class threshold {image_id} {name}")
            objects = grouped.get(name, [])
            frac = max((ob[-1] for ob in objects), default=0.0)
            for record in (row, cls):
                area(record["max_box_frac"], frac)
            counts["image_classes"] += 1
            counts["positive_image_classes"] += label == 1
            counts["missed_image_classes"] += intflag(cls["miss"])
            n = int(hist[index])
            totals = check_row_counts(row, n)
            counts["foreground_pixels"] += n
            counts["foreground_to_bg_pixels"] += totals[0]
            verify(int(row["gt_background_px"]) == hist[0], f"background denominator {image_id}")
            reverse_total += int(row["reverse_bg_px"])
            if not objects:
                verify(int(row["outside_px"]) == n and int(row["ambiguous_px"]) == 0, f"outside {image_id} {name}")
                counts["outside_box_foreground_px"] += n
                continue
            coverage = np.zeros_like(mask, dtype=np.uint16)
            for _, x1, y1, x2, y2, _ in objects:
                coverage[y1:y2, x1:x2] += 1
            obj_mask = mask == index
            unassigned = int(np.count_nonzero(obj_mask & (coverage == 0)))
            ambiguous = int(np.count_nonzero(obj_mask & (coverage > 1)))
            verify(int(row["ambiguous_px"]) == ambiguous and int(row["outside_px"]) == unassigned,
                   f"overlap/outside {image_id} {name}")
            counts["outside_box_foreground_px"] += unassigned
            counts["ambiguous_foreground_px"] += ambiguous
            exclusive = obj_mask & (coverage == 1)
            attributed = np.zeros(3, dtype=np.int64)
            for k, x1, y1, x2, y2, _ in objects:
                n_in_box = int(exclusive[y1:y2,x1:x2].sum())
                counts["uniquely_assigned_foreground_px"] += n_in_box
                attributed += check_row_counts(seg_objects[k], n_in_box)
            verify(all(attributed <= totals) and sum(totals-attributed) == ambiguous+unassigned,
                   f"seg pixel conservation {image_id} {name}")
        verify(0 <= reverse_total <= hist[0], f"background to foreground predictions {image_id}")
        counts["background_to_foreground_px"] += reverse_total
    verify(counts["uniquely_assigned_foreground_px"] + counts["ambiguous_foreground_px"]
           + counts["outside_box_foreground_px"] == counts["foreground_pixels"], "global foreground conservation")
    return {"passed":True, "train_images":len(allowed), "official_val_overlap":len(allowed & set(ids[len(train):])),
            "counts":dict(counts), "sha256":{f"{n}.csv":hashlib.sha256((out / f"{n}.csv").read_bytes()).hexdigest() for n in raw},
            "checks":["independent seed-42 split", "XML box edges and areas", "20 labels per image and thresholded misses",
                      "original-resolution ground-truth pixel histograms", "unique, overlapping and outside same-class boxes",
                      "predicted pixel count conservation", "detection status from overlap and matching fields",
                      "reference box IoU, displacement and scale from saved edges"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--class-threshold", type=float, default=0.5)
    parser.add_argument("--analysis", type=Path, help="directory with class_area.csv")
    args = parser.parse_args()
    result = verify_run(args.data, args.out, args.class_threshold)
    metadata = json.loads((args.out / "meta.json").read_text(encoding="utf-8-sig"))
    verify(metadata["epoch"] == 21 and metadata["checkpoint_sha256"] ==
           "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f", "checkpoint identity")
    for key, digest in metadata["sha256"].items():
        verify(result["sha256"][key+".csv"] == digest, f"extractor hash mismatch: {key}")
    if args.analysis:
        allowed = set(metadata["ids"])
        raw = {name:read_groups(args.out / f"{name}.csv", allowed) for name in ("cls","det","seg")}
        result["independently_recomputed_analysis_rows"] = verify_analysis(args.analysis/"class_area.csv", raw)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["counts"]), flush=True)
