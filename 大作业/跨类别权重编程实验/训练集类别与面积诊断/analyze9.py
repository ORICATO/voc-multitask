"""Summarize epoch-21 native predictions on the training partition only."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


AREAS = ("small", "medium", "large")
GEOMETRY = ("dx", "dy", "log_w", "log_h", "edge_l", "edge_r", "edge_t", "edge_b")
METRICS = (
    ("cls_miss_pct", "classification_miss_pct", "cls_image_n"),
    ("loc_pct", "localization_pct", "det_image_n"),
    ("uncovered_pct", "uncovered_pct", "det_image_n"),
    ("det_miss_pct", "det_miss_pct", "det_image_n"),
    ("seg_bg_pct", "seg_bg_pct", "seg_image_n"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def integer(row, key):
    return int(row[key])


def pct(n, d):
    return 100 * n / d if d else None


def area_bin(value):
    if value in ("", None):
        return "missing"
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        return "missing"
    return "small" if x < .05 else "medium" if x < .20 else "large"


def half(image_id):
    return "A" if hashlib.sha256(image_id.encode()).digest()[0] % 2 == 0 else "B"


def groups(rows, area_key):
    result = defaultdict(list)
    for r in rows:
        for split in ("full", half(r["image_id"])):
            for name in (r["class_name"], "ALL"):
                for area in (area_bin(r[area_key]), "all"):
                    result[split, name, area].append(r)
    return result


def n_images(rows):
    return len({r["image_id"] for r in rows})


def summarize(classification, detections, segmentation):
    cls_misses = [r for r in classification if integer(r, "miss")]
    loc = sum(r["status"] == "localization" for r in detections)
    uncovered = sum(r["status"] == "uncovered" for r in detections)
    competition = sum(r["status"] == "competition" for r in detections)
    matched = sum(r["status"] == "matched" for r in detections)
    assert loc + uncovered + competition + matched == len(detections)
    seg = [r for r in segmentation if integer(r, "gt_px") > 0]
    px, bg, correct, other = (sum(integer(r, key) for r in seg)
                              for key in ("gt_px", "bg_px", "correct_px", "wrong_fg_px"))
    assert px == bg + correct + other
    localized_misses = sum(float(r["localized_score"]) >= .40 for r in cls_misses)
    uncovered_other_class = sum(r["status"]=="uncovered" and float(r["best_other_iou"])>=.5 for r in detections)
    return dict(cls_positive=len(classification), cls_image_n=n_images(classification),
                cls_misses=len(cls_misses), classification_miss_pct=pct(len(cls_misses), len(classification)),
                cls_misses_box_score_ge040=localized_misses,
                det_objects=len(detections), det_image_n=n_images(detections), det_matched=matched,
                det_misses=loc + uncovered + competition, det_localization=loc, det_uncovered=uncovered,
                det_competition=competition, det_uncovered_but_other_class_iou_ge050=uncovered_other_class,
                localization_pct=pct(loc,len(detections)),
                uncovered_pct=pct(uncovered, len(detections)),
                det_miss_pct=pct(loc + uncovered + competition, len(detections)),
                seg_boxes=len(segmentation), seg_boxes_with_pixels=len(seg), seg_image_n=n_images(seg),
                seg_px=px, seg_bg_px=bg, seg_correct_px=correct, seg_wrong_fg_px=other,
                seg_bg_pct=pct(bg,px), seg_wrong_fg_pct=pct(other,px),
                seg_average_box_bg_pct=statistics.mean(pct(integer(r,"bg_px"), integer(r,"gt_px"))
                                                        for r in seg) if seg else None)


def compare_sizes(table, names):
    pairs, patterns = [], {}
    for split, support in (("full",10), ("A",5), ("B",5)):
        per_metric = {}
        for metric, column, image_count in METRICS:
            eligible = []
            for name in names:
                small, large = (table[split, name, size] for size in ("small", "large"))
                s, l = small[column], large[column]
                difference = s-l if s is not None and l is not None else None
                enough = min(small[image_count], large[image_count]) >= support
                pairs.append(dict(split=split,measure=metric,class_name=name,small_images=small[image_count],
                                  large_images=large[image_count], small_pct=s, large_pct=l,
                                  small_minus_large_pp=difference, eligible=int(enough)))
                if enough:
                    eligible.append((name,difference))
            diffs = [d for _, d in eligible]
            per_metric[metric] = dict(
                eligible=len(eligible), minimum_distinct_images_per_size=support,
                small_worse=sum(d > 0 for d in diffs), small_better=sum(d < 0 for d in diffs),
                small_worse_by_at_least_5pp=[c for c,d in eligible if d >= 5],
                small_better_by_at_least_5pp=[c for c,d in eligible if d <= -5],
                median_small_minus_large_pp=statistics.median(diffs) if diffs else None)
        patterns[split] = per_metric
    for metric,_,_ in METRICS:
        def good(split):
            return {r["class_name"] for r in pairs if r["split"] == split and r["measure"] == metric
                    and r["eligible"] and r["small_minus_large_pp"] > 0}
        patterns["full"][metric]["classes_small_worse_in_both_supported_halves"] = sorted(
            good("full") & good("A") & good("B"))
    return pairs, patterns


def geometry_table(group, names):
    result = []
    for name in [*names,"ALL"]:
        for size in ["all",*AREAS]:
            objects = group["full",name,size]
            for status in ("localization","matched"):
                rows = [r for r in objects if r["status"] == status]
                record = dict(class_name=name, area=size, status=status, objects=len(rows), images=n_images(rows))
                for key in GEOMETRY:
                    values = [float(r[key]) for r in rows if r[key] not in ("",None)]
                    if len(values) != len(rows) or not all(math.isfinite(x) for x in values):
                        raise ValueError(f"Missing/nonfinite geometry for {name} {size} {status} {key}")
                    record["median_" + key] = statistics.median(values) if values else None
                record["w_too_large"] = sum(float(r["log_w"]) > 0 for r in rows)
                record["h_too_large"] = sum(float(r["log_h"]) > 0 for r in rows)
                result.append(record)
    return result


def semantic_coverage(rows, names, seg_rows):
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["class_name"]].append(r)
    result = []
    for name in [*names,"ALL"]:
        semantic = rows if name == "ALL" else by_name[name]
        boxes = seg_rows["full",name,"all"]
        counts = {k:sum(integer(r,k) for r in semantic)
                  for k in ("gt_px","bg_px","correct_px","wrong_fg_px","ambiguous_px","outside_px","reverse_bg_px")}
        bg_by_image = {r["image_id"]:integer(r,"gt_background_px") for r in semantic}
        assigned = sum(integer(r,"gt_px") for r in boxes)
        if counts["gt_px"] != counts["bg_px"] + counts["correct_px"] + counts["wrong_fg_px"]:
            raise ValueError("Semantic partition failed: " + name)
        if counts["gt_px"] != assigned + counts["ambiguous_px"] + counts["outside_px"]:
            raise ValueError("Attribution partition failed: " + name)
        result.append(dict(class_name=name,**counts,assigned_px=assigned,assigned_pct=pct(assigned, counts["gt_px"]),
                           semantic_fg_to_bg_pct=pct(counts["bg_px"],counts["gt_px"]),
                           true_bg_px=sum(bg_by_image.values()),
                           true_bg_to_class_pct=pct(counts["reverse_bg_px"],sum(bg_by_image.values()))))
    return result


def analyze(raw, output):
    meta = json.loads((raw/"meta.json").read_text(encoding="utf-8-sig"))
    if (meta["epoch"],meta["train_partition_n"],meta["official_partition_excluded_n"]) != (21,1258,315):
        raise ValueError("Unexpected checkpoint or training partition.")
    classification, detections, segmentation, semantic = (
        read_csv(raw / f"{name}.csv") for name in ("cls","det","seg","seg_image"))
    ids = {r["image_id"] for r in classification}
    names = sorted({r["class_name"] for r in classification})
    if len(meta["ids"]) != len(ids) or set(meta["ids"]) != ids or sorted(meta["classes"]) != names:
        raise ValueError("IDs/classes do not match inference manifest.")
    for kind in ("cls","det","seg","seg_image"):
        if hashlib.sha256((raw/(kind+".csv")).read_bytes()).hexdigest() != meta["sha256"][kind]:
            raise ValueError("Inconsistent inference export: " + kind)
    if len(names) != 20 or len(classification) != 20*len(ids) or len({(r["image_id"],r["class_name"])
                  for r in classification}) != len(classification):
        raise ValueError("Expected distinct image and VOC class label rows.")
    if len(semantic) != 20*len(ids) or {(r["image_id"],r["class_name"]) for r in classification} != {
            (r["image_id"],r["class_name"]) for r in semantic}:
        raise ValueError("Semantic image/class coverage differs.")
    if {(r["image_id"],r["class_name"],r["box_index"]) for r in segmentation} != {
            (r["image_id"],r["class_name"],r["box_index"]) for r in detections} or len(segmentation)!=len(detections):
        raise ValueError("Segmentation/detection box coverage differs.")
    if any(r["image_id"] not in ids or r["class_name"] not in names for r in detections):
        raise ValueError("Unexpected box ID or class.")
    positive = [r for r in classification if integer(r,"label")==1]
    cl, det, seg = (groups(rs,k) for rs,k in ((positive,"max_box_frac"),(detections,"area_frac"),(segmentation,"area_frac")))
    table, out = {}, []
    for split in ("full","A","B"):
        for name in [*names,"ALL"]:
            for size in ["all",*AREAS,"missing"]:
                key = (split,name,size)
                table[key] = summarize(cl[key],det[key],seg[key])
                out.append(dict(split=split,class_name=name,area=size,**table[key]))
    pairs, patterns = compare_sizes(table,names)
    coverage = semantic_coverage(semantic,names,seg)
    geometry = geometry_table(det,names)
    localized = {c:table["full",c,"all"]["cls_misses_box_score_ge040"] for c in names}
    fg_bg = [r for r in coverage if r["class_name"]!="ALL" and r["bg_px"] > r["reverse_bg_px"]]
    fg_confusion = [r["class_name"] for r in coverage if r["class_name"]!="ALL" and r["bg_px"] > r["wrong_fg_px"]]
    result = dict(images=len(ids), classes=names, checkpoint_sha256=meta["checkpoint_sha256"],
                  inference_settings=meta["settings"], half_images={s:sum(half(i)==s for i in ids) for s in ("A","B")},
                  labels={str(i):sum(integer(r,"label")==i for r in classification) for i in (-1,0,1)},
                  area_definition={"small":"0 < box area / original image area < 0.05",
                                   "medium":"[0.05, 0.20)", "large":">= 0.20",
                                   "classification":"largest same-class ground-truth box for the image-class",
                                   "segmentation":"true-class pixels covered by exactly one same-class GT box"},
                  image_split_definition="SHA256 UTF8 image_id, even first byte A, odd B; descriptive only",
                  counts_by_area={s:table["full","ALL",s] for s in ["all",*AREAS,"missing"]},
                  cross_class=patterns, classes_with_locally_evidenced_cls_misses=localized,
                  semantic_coverage=coverage[-1],classes_with_more_fg_to_bg_than_bg_to_class=[r["class_name"] for r in fg_bg],
                  classes_with_more_fg_to_bg_than_to_wrong_fg=fg_confusion)
    output.mkdir(parents=True,exist_ok=True)
    for filename, rows in (("class_area.csv",out),("paired_classes.csv",pairs),
                           ("detection_geometry.csv",geometry),("semantic_coverage.csv",coverage)):
        write_csv(output / filename,rows)
    (output / "patterns.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    args = parser.parse_args()
    report=analyze(args.raw,args.output or args.raw / "analysis")
    print("Images:",report["images"],"whole-training counts:",report["counts_by_area"]["all"])
