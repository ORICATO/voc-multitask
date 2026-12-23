"""Audit weak classes, box errors, and parameter evidence for the frozen IK29."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent / "INIT-KD_ep29_提交分优化"
sys.path.insert(0, str(EXPERIMENT))
from run import MODEL_SHA, batches, load_model, make_dataset, read_original
from metrics import box_iou, confusion_matrix, detection_map, macro_f1
import overall_rules as rules
from voc_heads import VOC_CLASSES
from voc_heads.assignment import STRIDES, make_points, valid_points
from voc_heads.detection import _classwise_nms, _flatten

SCORE = 0.50
GAPS = (0.25, 0.50, 1.0)
PYRAMIDS = ("P3", "P4", "P5", "P6", "P7")
MISS_REASONS = ("low_score", "class_conflict", "wrong_class_box", "no_box_iou50")


def load_verified():
    proof = json.loads((EXPERIMENT / "verification.json").read_text(encoding="utf-8"))
    if proof["released"] or proof["weight_sha256"] != MODEL_SHA:
        raise ValueError("Expected the retained, verified IK29 checkpoint and locked rule")
    path = EXPERIMENT / proof["prediction_archive"]["path"]
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != proof["prediction_archive"]["sha256"]:
            raise ValueError("Verified predictions failed the SHA-256 check")
    with zipfile.ZipFile(path) as archive:
        ids = archive.read("ids.txt").decode("utf-8").split()
        if len(ids) != 315 or len(set(ids)) != 315:
            raise ValueError("Expected 315 unique verified validation IDs")

        def load_mode(mode):
            output = []
            for image_id in ids:
                with np.load(io.BytesIO(archive.read(f"{mode}/{image_id}.npz")), allow_pickle=False) as record:
                    output.append(dict(record))
            return output

        return ids, load_mode("native"), load_mode("joint"), load_mode("ground_truth"), proof


def classification_rows(predictions, truth):
    p = predictions >= 0.5
    tp = np.count_nonzero(p & (truth == 1), axis=0)
    fp = np.count_nonzero(p & (truth == -1), axis=0)
    fn = np.count_nonzero(~p & (truth == 1), axis=0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return tp, fp, fn, f1


def trace_levels(outputs, geometry):
    """Keep the original FCOS layer through the exact course NMS path."""
    shapes = [level.class_logits.shape[-2:] for level in outputs]
    points, _ = make_points(shapes, outputs[0].class_logits.device)
    grids = points.split([h * w for h, w in shapes])
    levels = [(_flatten(l.class_logits).sigmoid() * _flatten(l.centerness_logits).sigmoid()).sqrt() for l in outputs]
    distances = [_flatten(l.distances) for l in outputs]
    results = []
    for image, geo in enumerate(geometry):
        boxes, scores, labels, sources = [], [], [], []
        for order, (grid, level_scores, offsets) in enumerate(zip(grids, levels, distances, strict=True)):
            image_scores = level_scores[image]
            loc, classes = torch.where((image_scores > .05) & valid_points(grid, geo)[:, None])
            accepted = image_scores[loc, classes]
            if accepted.numel() > 1000:
                accepted, top = accepted.topk(1000)
                loc, classes = loc[top], classes[top]
            xy = grid[loc]
            ltrb = offsets[image, loc]
            boxes.append(torch.cat((xy - ltrb[:, :2], xy + ltrb[:, 2:]), dim=-1))
            scores.append(accepted)
            labels.append(classes + 1)
            sources.append(torch.full_like(classes, order))
        original_boxes = geo.boxes_to_original(torch.cat(boxes))
        valid = (original_boxes[:, 2:] > original_boxes[:, :2]).all(dim=1) & original_boxes.isfinite().all(dim=1)
        a = original_boxes[valid]
        b, c, d = (torch.cat(x)[valid] for x in (scores, labels, sources))
        keep = _classwise_nms(a, b, c, .6, 100)
        results.append({"boxes": a[keep], "scores": b[keep], "labels": c[keep], "layers": d[keep]})
    return results


def verify_image(current, archived, image_id):
    for key in ("class_present", "labels", "mask"):
        if not np.array_equal(current[key].cpu().numpy(), archived[key]):
            raise RuntimeError(f"{image_id}: replay changed verified {key}")
    for key, tolerance in (("boxes", 0.001), ("scores", 0.000002)):
        if not np.allclose(current[key].cpu().numpy(), archived[key], rtol=0, atol=tolerance):
            raise RuntimeError(f"{image_id}: replay changed verified {key}")


def margin_counts(scores, target):
    """Count background wins where reducing its logit could expose a foreground class."""
    foreground, label = scores[1:].max(0)
    label = label + 1
    gap = scores[0] - foreground
    bg_prediction = gap >= 0
    rescuable = bg_prediction & (target > 0) & (target <= 20) & (label == target)
    background = bg_prediction & (target == 0)
    cum = {}
    for limit in GAPS:
        inside = gap <= limit
        cum[limit] = torch.stack([
            torch.bincount(label[rescuable & inside], minlength=21),
            torch.bincount(label[background & inside], minlength=21),
        ]).cpu().numpy()
    return cum


@torch.inference_mode()
def trace_model(root, weights, ids, native, joint, truth):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(read_original(weights)["model"])
    layer_data = {}
    classification = {}
    canvas_areas = {}
    margins = {limit: np.zeros((2, 21), dtype=np.int64) for limit in GAPS}
    index = {image_id: i for i, image_id in enumerate(ids)}
    for images, geo, keys in batches(make_dataset(root, ids)):
        outputs = model(images, geo)
        probabilities, present = model.heads.classification.predict(outputs["classification"], threshold=.5)
        boxes = trace_levels(outputs["detection"], geo)
        masks = model.heads.segmentation.predict(outputs["segmentation"], geo)
        for k, image_id in enumerate(keys):
            row = index[image_id]
            item = {**boxes[k], "class_probabilities": probabilities[k], "class_present": present[k], "mask": masks[k]}
            verify_image(item, native[row], image_id)
            context = rules.prepare(item, outputs["segmentation"][k], geo[k])
            joint_logits = context.restored.clone()
            joint_logits[1:] -= .75 * context.image_penalty[:, None, None]
            joint_logits += .8 * context.box_boost
            result = {
                **item, "class_present": rules.apply_cls(context, "box_and_mask"),
                "scores": rules.apply_det(context, "box_mask"), "mask": joint_logits.argmax(0).to(torch.uint8),
            }
            verify_image(result, joint[row], image_id)
            classification[image_id] = (
                probabilities[k].cpu().numpy(), context.det_max.cpu().numpy(),
                context.per_class_max(context.scores * (context.support >= .10)).cpu().numpy(),
            )
            layer_data[image_id] = boxes[k]["layers"].cpu().numpy()
            gt = truth[row]
            area = (gt["boxes"][:, 2:] - gt["boxes"][:, :2]).prod(1)
            rh, rw = geo[k].resized_size
            oh, ow = geo[k].original_size
            canvas_areas[image_id] = area * (rh / oh) * (rw / ow)
            for limit, counts in margin_counts(joint_logits, torch.as_tensor(gt["mask"], device=images.device)).items():
                margins[limit] += counts
    if list(layer_data) != ids:
        raise ValueError("Replayed FCOS layer tags differ from the verified validation order")
    return layer_data, classification, canvas_areas, margins


def match_boxes(row, gt, overlaps):
    matches = np.full(len(gt["labels"]), -1, dtype=int)
    for pred in np.argsort(-row["scores"], kind="stable"):
        if row["scores"][pred] < SCORE:
            break
        options = np.flatnonzero(gt["labels"] == row["labels"][pred])
        if len(options):
            best = options[np.argmax(overlaps[pred, options])]
            if overlaps[pred, best] >= .5 and matches[best] < 0:
                matches[best] = pred
    return matches


def detection_evidence(ids, native, joint, truth, layers, areas):
    tp = np.zeros((2, 20), dtype=np.int64)
    confident = np.zeros_like(tp)
    misses = {key: np.zeros(20, dtype=np.int64) for key in MISS_REASONS}
    examples = {key: defaultdict(list) for key in MISS_REASONS}
    gt_counts = np.zeros(20, dtype=np.int64)
    sizes = {name: {"gt": 0, "tp_joint": 0, "no_same_label_iou50": 0} for name in ("small", "medium", "large")}
    matches_by_level = defaultdict(list)
    near_by_level = np.zeros(5, dtype=np.int64)
    for image_id, before, after, gt in zip(ids, native, joint, truth, strict=True):
        if not np.array_equal(before["boxes"], after["boxes"]) or not np.array_equal(before["labels"], after["labels"]):
            raise ValueError("Locked joint rule should keep the native box geometry and labels")
        overlaps = box_iou(after["boxes"], gt["boxes"])
        baseline = match_boxes(before, gt, overlaps)
        combined = match_boxes(after, gt, overlaps)
        for mode, pred, matched in ((0, before, baseline), (1, after, combined)):
            confident[mode] += np.bincount(pred["labels"][pred["scores"] >= SCORE], minlength=21)[1:]
            tp[mode] += np.bincount(gt["labels"][matched >= 0], minlength=21)[1:]
        for index, label in enumerate(gt["labels"]):
            gt_counts[label - 1] += 1
            area = areas[image_id][index]
            band = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            sizes[band]["gt"] += 1
            candidate = combined[index]
            if candidate >= 0:
                sizes[band]["tp_joint"] += 1
                gt_size = gt["boxes"][index, 2:] - gt["boxes"][index, :2]
                found = after["boxes"][candidate, 2:] - after["boxes"][candidate, :2]
                if (gt_size > 0).all():
                    matches_by_level[layers[image_id][candidate]].append((found / gt_size).tolist())
                continue
            same = after["labels"] == label
            ranked = same & (overlaps[:, index] >= .5)
            if ranked.any():
                reason = "low_score" if after["scores"][ranked].max() < SCORE else "class_conflict"
            else:
                sizes[band]["no_same_label_iou50"] += 1
                if same.any():
                    best = np.flatnonzero(same)[np.argmax(overlaps[same, index])]
                    if overlaps[best, index] >= .4:
                        near_by_level[layers[image_id][best]] += 1
                reason = "wrong_class_box" if (overlaps[:, index] >= .5).any() else "no_box_iou50"
            misses[reason][label - 1] += 1
            if len(examples[reason][label]) < 3 and image_id not in examples[reason][label]:
                examples[reason][label].append(image_id)
    if not np.array_equal(sum(misses.values()), gt_counts - tp[1]):
        raise ValueError("Miss categories must account for every unmatched joint GT")
    by_level = []
    for k, name in enumerate(PYRAMIDS):
        sample = np.asarray(matches_by_level[k])
        ratios = [float(x) for x in np.median(sample, axis=0)] if len(sample) else [None, None]
        by_level.append({
            "level": name, "stride": STRIDES[k], "matched_gt": len(sample),
            "median_width_ratio": ratios[0], "median_height_ratio": ratios[1],
            "near_miss_best_iou_040_050": int(near_by_level[k]),
        })
    return gt_counts, tp, confident - tp, misses, examples, sizes, by_level


def class_evidence(ids, native, joint, truth, observations):
    labels = np.stack([r["class_labels"] for r in truth])
    before = np.stack([r["class_present"] for r in native]) >= .5
    after = np.stack([r["class_present"] for r in joint]) >= .5
    native_tp, native_fp, native_fn, native_f1 = classification_rows(before, labels)
    joint_tp, joint_fp, joint_fn, joint_f1 = classification_rows(after, labels)
    maximum = np.stack([observations[i][1] for i in ids])
    supported = np.stack([observations[i][2] for i in ids])
    added = after & ~before
    rows = []
    for k, name in enumerate(VOC_CLASSES):
        y = labels[:, k]
        false_add = added[:, k] & (y == -1)
        true_add = added[:, k] & (y == 1)
        fn = ~after[:, k] & (y == 1)
        fp = after[:, k] & (y == -1)
        values = maximum[:, k]
        values_supported = supported[:, k]
        mid = (values >= .5) & (values < .75)
        rows.append({
            "class": name, "class_present_gt": int(np.count_nonzero(y == 1)),
            "native_f1_pct": float(native_f1[k] * 100), "joint_f1_pct": float(joint_f1[k] * 100),
            "native_tp": int(native_tp[k]), "native_fp": int(native_fp[k]), "native_fn": int(native_fn[k]),
            "joint_tp": int(joint_tp[k]), "joint_fp": int(joint_fp[k]), "joint_fn": int(joint_fn[k]),
            "joint_added_tp": int(true_add.sum()), "joint_added_fp": int(false_add.sum()),
            "joint_added_tp_det_050_to_075": int(np.count_nonzero(true_add & mid)),
            "joint_added_fp_det_050_to_075": int(np.count_nonzero(false_add & mid)),
            "joint_fn_det_below_040": int(np.count_nonzero(fn & (values < .4))),
            "joint_fn_mask_supported_det_below_040": int(np.count_nonzero(fn & (values_supported < .4))),
            "joint_false_positive_examples": [ids[i] for i in np.flatnonzero(fp)[:3]],
            "joint_false_negative_examples": [ids[i] for i in np.flatnonzero(fn)[:3]],
        })
    return rows


def combine_classes(native, joint, truth, classes, detected, margins):
    boxes_gt, tp, fp, missed, _, _, _ = detected
    native_ap = detection_map(native, truth)[1]
    joint_ap = detection_map(joint, truth)[1]
    truth_masks = [row["mask"] for row in truth]
    native_seg = confusion_matrix([row["mask"] for row in native], truth_masks)
    joint_seg = confusion_matrix([row["mask"] for row in joint], truth_masks)
    pixels = joint_seg.sum(1)
    report = []
    for k, row in enumerate(classes):
        i = k + 1
        native_iou = 100.0 * native_seg[i, i] / (native_seg[i].sum() + native_seg[:, i].sum() - native_seg[i, i])
        joint_iou = 100.0 * joint_seg[i, i] / (pixels[i] + joint_seg[:, i].sum() - joint_seg[i, i])
        seg_misses = pixels[i] - joint_seg[i, i]
        diag = {
            **row, "gt_boxes": int(boxes_gt[k]),
            "native_ap50_pct": native_ap[k] * 100, "joint_ap50_pct": joint_ap[k] * 100,
            "det_native_tp_at_050": int(tp[0, k]), "det_joint_tp_at_050": int(tp[1, k]),
            "det_native_fp_at_050": int(fp[0, k]), "det_joint_fp_at_050": int(fp[1, k]),
            "det_joint_fn_at_050": int(boxes_gt[k] - tp[1, k]),
            **{f"det_fn_{reason}": int(values[k]) for reason, values in missed.items()},
            "native_iou_pct": float(native_iou), "joint_iou_pct": float(joint_iou),
            "seg_gt_pixels": int(pixels[i]), "seg_miss_pixels": int(seg_misses),
            "seg_gt_as_bg": int(joint_seg[i, 0]),
            "seg_gt_as_other_foreground": int(seg_misses - joint_seg[i, 0]),
            "seg_bg_as_class": int(joint_seg[0, i]),
            "seg_other_foreground_as_class": int(joint_seg[1:, i].sum() - joint_seg[i, i]),
        }
        for limit in GAPS:
            diag[f"seg_recover_margin_le_{limit:.2f}"] = int(margins[limit][0, i])
            diag[f"seg_bg_risk_margin_le_{limit:.2f}"] = int(margins[limit][1, i])
        report.append(diag)
    return report, joint_seg


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: " ".join(v) if isinstance(v, list) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    ids, native, joint, truth, proof = load_verified()
    layers, observations, areas, margins = trace_model(args.course_root, args.weights, ids, native, joint, truth)
    classes = class_evidence(ids, native, joint, truth, observations)
    detected = detection_evidence(ids, native, joint, truth, layers, areas)
    table, joint_confusion = combine_classes(native, joint, truth, classes, detected, margins)
    for key, expected in (("joint_f1_pct", "f1"), ("joint_ap50_pct", "mAP50")):
        if abs(np.mean([row[key] for row in table]) / 100 - proof["scores"]["joint"][expected]) > 1e-12:
            raise RuntimeError(f"Per-class rescore disagrees with verified {expected}")
    if not np.isclose(sum(row["joint_iou_pct"] for row in table) + (
        100 * joint_confusion[0, 0] / (joint_confusion[0].sum() + joint_confusion[:, 0].sum() - joint_confusion[0, 0])
    ), 2100 * proof["scores"]["joint"]["mIoU"]):
        raise RuntimeError("Per-class rescore disagrees with verified mIoU")
    _, det_tp, det_fp, misses, examples, sizes, by_level = detected
    output = {
        "validation_images": len(ids), "verified_images": len(layers),
        "weight_sha256": MODEL_SHA, "prediction_archive_sha256": proof["prediction_archive"]["sha256"],
        "mode": "joint", "precision": "FP32", "box_diagnostic_score_threshold": SCORE, "iou50": .5,
        "scores": {mode: {name: score[name] for name in ("f1", "mAP50", "mIoU", "mean")}
                   for mode, score in proof["scores"].items()},
        "classes": table, "size_evidence": sizes, "layer_evidence": by_level,
        "box_summary": {
            "gt": int(sum(row["gt_boxes"] for row in table)),
            "native_tp": int(det_tp[0].sum()), "joint_tp": int(det_tp[1].sum()),
            "native_fp": int(det_fp[0].sum()), "joint_fp": int(det_fp[1].sum()),
            "joint_fn_reasons": {name: int(values.sum()) for name, values in misses.items()},
            "examples": {name: {VOC_CLASSES[int(k)-1]: val for k, val in records.items()} for name, records in examples.items()},
        },
        "background_margin_evidence": {
            str(limit): {"recoverable_fg_pixels": int(values[0].sum()), "at_risk_true_bg_pixels": int(values[1].sum())}
            for limit, values in margins.items()
        },
        "segmentation_truth_foreground_to_bg": int(joint_confusion[1:, 0].sum()),
        "segmentation_true_bg_pixels": int(joint_confusion[0].sum()),
        "joint_segmentation_confusion": joint_confusion.tolist(),
    }
    write_csv(HERE / "逐类诊断.csv", table)
    write_csv(HERE / "FCOS层证据.csv", by_level)
    (HERE / "参数诊断.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified the unchanged native and joint predictions for {len(layers)} validation images")
    print("Box misses:", output["box_summary"]["joint_fn_reasons"])
    print("Background margins:", output["background_margin_evidence"])
    print("FCOS layer evidence:", by_level)


if __name__ == "__main__":
    main()
