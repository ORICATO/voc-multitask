"""Match a fixed starting student's native detections to shared two-view FCOS teacher evidence."""
from collections.abc import Mapping
import hashlib
import math

import numpy as np
import torch

from evidence import _iou, _ordered, _save_rows, match_instances
from student import _view
from voc_heads.assignment import assign_points, make_points, valid_points


VIEWS = ("original", "flip")
TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
MARGIN = .10


def _native_batch(model, batch):
    head = model.heads.detection
    device = next(head.parameters()).device
    images = torch.stack([s["image"] for s in batch]).to(device)
    geometry = [s["geometry"] for s in batch]
    outputs = head(model.backbone(images))
    pred = head.predict(outputs, geometry, score_threshold=.05, nms_iou=.60)
    points, strides = make_points([o.class_logits.shape[-2:] for o in outputs], device)
    result = []
    for s, g, p in zip(batch, geometry, pred, strict=True):
        boxes, labels = s["boxes"].to(device), s["labels"].to(device)
        matches, _ = assign_points(points, strides, valid_points(points, g), boxes, labels,
                                   boundaries=head.boundaries)
        counts = torch.bincount(matches[matches >= 0], minlength=len(labels)).cpu().tolist()
        result.append(({k: p[k].cpu().tolist() for k in ("boxes", "labels", "scores")}, counts))
    return result


def _annotation(sample, teacher_row, native):
    iid, size = sample["image_id"], list(sample["original_size"])
    gt = {k: sample["original_" + k].cpu().tolist() for k in ("boxes", "labels")}
    boxes = np.asarray(gt["boxes"], dtype=np.float32).reshape(-1, 4)
    teacher_gt = teacher_row["gt"]
    tboxes = np.asarray(teacher_gt["boxes"], dtype=np.float32).reshape(-1, 4)
    if (teacher_row["id"] != iid or size != teacher_row["size"] or gt["labels"] != teacher_gt["labels"]
            or boxes.shape != tboxes.shape or not np.allclose(boxes, tboxes, rtol=0, atol=.01)
            or len(teacher_row["instances"]) != len(boxes)):
        raise ValueError(f"Different teacher and student image, size or XML objects: {iid}")
    # The 512 and 640 inverse letterbox operations can differ by a few ULPs. Recover
    # original integer VOC edges for the size/crowding test without changing decoder matches.
    xml = np.rint(boxes)
    if (not np.allclose(xml, boxes, rtol=0, atol=.01) or not np.allclose(xml, tboxes, rtol=0, atol=.01)
            or not (xml[:, 2:] > xml[:, :2]).all()):
        raise ValueError(f"Ground-truth coordinates do not recover valid original VOC edges: {iid}")
    areas = (xml[:, 2:] - xml[:, :2]).prod(1)
    inter = np.maximum(0, np.minimum(xml[:, None, 2:], xml[None, :, 2:])
                      - np.maximum(xml[:, None, :2], xml[None, :, :2])).prod(2)
    np.fill_diagonal(inter, 0)
    max_overlap = np.max(inter, axis=1, initial=0) / areas
    views = teacher_row["views"]
    teacher_matches = {v: match_instances(views[v], teacher_gt) for v in VIEWS}
    student_matches = {v: match_instances(native[v][0], gt) for v in VIEWS}
    tiou = {v: _iou(views[v]["boxes"], tboxes) for v in VIEWS}
    siou = {v: _iou(native[v][0]["boxes"], boxes) for v in VIEWS}
    instances = []
    for j, obj in enumerate(teacher_row["instances"]):
        if obj["gt_index"] != j or obj["label"] != gt["labels"][j]:
            raise ValueError(f"Wrong teacher object order: {iid}/{j}")
        area_fraction = float(areas[j]) / math.prod(size)
        tiny = area_fraction < .01
        crowded = float(max_overlap[j]) >= .5
        target = tiny or crowded
        tm = {v: teacher_matches[v].get(j) for v in VIEWS}
        sm = {v: student_matches[v].get(j) for v in VIEWS}
        if tm != obj["matches"]:
            raise ValueError(f"Shared teacher match cannot be reproduced: {iid}/{j}")
        t = {v: float(tiou[v][tm[v], j]) if tm[v] is not None else None for v in VIEWS}
        s = {v: float(siou[v][sm[v], j]) if sm[v] is not None else None for v in VIEWS}
        count = {v: native[v][1][j] for v in VIEWS}
        eligible = {v: target and tm[v] is not None and count[v] > 0 for v in VIEWS}
        cls = {v: eligible[v] and sm[v] is None for v in VIEWS}
        box = {v: eligible[v] and (sm[v] is None or t[v] >= s[v] + MARGIN) for v in VIEWS}
        instances.append({**obj, "tiny": tiny, "crowded": crowded, "target_group": target,
                          "area_fraction": area_fraction, "max_overlap_fraction": float(max_overlap[j]),
                          "student_matches": sm, "teacher_iou": t, "student_iou": s,
                          "points_by_view": count, "points_512": count["original"],
                          "eligible_by_view": eligible, "eligible": any(eligible.values()),
                          "distill_cls": cls, "distill_box": box})
    return {"id": iid, "size": size, "gt": teacher_gt, "student_gt": gt, "views": views,
            "student_views": {v: native[v][0] for v in VIEWS}, "instances": instances}


def summarize(rows):
    """Recompute coverage from persisted evidence, counting individual XML objects within views."""
    fields = ("target_gt", "target_with_points", "teacher_hits", "student_hits", "both_hits",
              "teacher_only_hits", "student_only_hits", "teacher_miss_student_miss",
              "teacher_hits_without_points", "teacher_only_without_points", "box_margin_without_points",
              "distill_cls", "distill_box", "distill_box_margin_only", "distill_cls_points", "distill_box_points",
              "images_distill_cls", "images_distill_box")
    by_view = {v: dict.fromkeys(fields, 0) for v in VIEWS}
    signatures = {k: dict.fromkeys(("both", "original_only", "flip_only", "neither"), 0)
                  for k in ("teacher_match", "student_match", "positive_points", "distill_cls", "distill_box")}
    counts = dict(images=0, gt=0, tiny_gt=0, crowded_gt=0, tiny_and_crowded_gt=0, target_gt=0)
    for row in rows.values() if isinstance(rows, Mapping) else rows:
        counts["images"] += 1
        counts["gt"] += len(row["instances"])
        for v in VIEWS:
            for name in ("distill_cls", "distill_box"):
                by_view[v]["images_" + name] += any(obj[name][v] for obj in row["instances"])
        for obj in row["instances"]:
            if not obj["target_group"]:
                continue
            counts["target_gt"] += 1
            counts["tiny_gt"] += obj["tiny"]
            counts["crowded_gt"] += obj["crowded"]
            counts["tiny_and_crowded_gt"] += obj["tiny"] and obj["crowded"]
            for v in VIEWS:
                c = by_view[v]
                t = obj["matches"][v] is not None
                s = obj["student_matches"][v] is not None
                n = obj["points_by_view"][v]
                cls, box = obj["distill_cls"][v], obj["distill_box"][v]
                c["target_gt"] += 1
                c["target_with_points"] += n > 0
                c["teacher_hits"] += t
                c["student_hits"] += s
                c["both_hits"] += t and s
                c["teacher_only_hits"] += t and not s
                c["student_only_hits"] += s and not t
                c["teacher_miss_student_miss"] += not t and not s
                c["teacher_hits_without_points"] += t and n == 0
                c["teacher_only_without_points"] += t and not s and n == 0
                c["box_margin_without_points"] += bool(t and s and n == 0 and
                                                        obj["teacher_iou"][v] >= obj["student_iou"][v] + MARGIN)
                c["distill_cls"] += cls
                c["distill_box"] += box
                c["distill_box_margin_only"] += box and not cls
                c["distill_cls_points"] += n if cls else 0
                c["distill_box_points"] += n if box else 0
            for key, flags in (("teacher_match", [obj["matches"][v] is not None for v in VIEWS]),
                               ("student_match", [obj["student_matches"][v] is not None for v in VIEWS]),
                               ("positive_points", [obj["points_by_view"][v] > 0 for v in VIEWS]),
                               ("distill_cls", [obj["distill_cls"][v] for v in VIEWS]),
                               ("distill_box", [obj["distill_box"][v] for v in VIEWS])):
                a, b = flags
                signature = ("neither", "flip_only", "original_only", "both")[2 * int(a) + int(b)]
                signatures[key][signature] += 1
    return {**counts, "by_view": by_view, "target_view_agreement": signatures,
            "native_score_floor": .05, "native_nms_iou": .60, "matching_score_min": .50,
            "matching_iou_min": .50, "box_iou_advantage_min": MARGIN,
            "tiny_area_fraction_lt": .01, "crowded_intersection_over_own_area_gte": .50}


@torch.inference_mode()
def build_student_cache(model, ds, ids, teacher_cache, *, path=None, batch_size=4):
    """Snapshot one unevolved starting student; both starts can share the same teacher_cache."""
    ids, order = _ordered(ds, ids)
    digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    if (digest != TRAIN_SHA or len(ids) != 1258 or set(ids) != set(teacher_cache)
            or model.training or ds.canvas != 512 or not ds.with_original or batch_size < 1
            or next(model.parameters()).dtype != torch.float32):
        raise ValueError("Expected the archived 1258 training IDs, FP32 eval-mode student and native 512 originals.")
    rows = {}
    with torch.autocast(device_type=next(model.parameters()).device.type, enabled=False):
        for start in range(0, len(ids), batch_size):
            batch = [ds[j] for j in order[start:start + batch_size]]
            if [s["image_id"] for s in batch] != ids[start:start + len(batch)]:
                raise ValueError("Student dataset image order changed during caching.")
            outputs = {v: _native_batch(model, [_view(s, v == "flip") for s in batch]) for v in VIEWS}
            for i, sample in enumerate(batch):
                iid = sample["image_id"]
                rows[iid] = _annotation(sample, teacher_cache[iid], {v: outputs[v][i] for v in VIEWS})
    if path:
        _save_rows(path, rows.values())
    return rows, summarize(rows)
