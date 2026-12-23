"""Trace post-NMS reference boxes to one native pre-NMS FCOS pyramid cell."""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch

from extract9 import NATIVE_SHA, as_np, sha, detect


def decode_pyramid(outputs, geometry, sample_index, threshold):
    from voc_heads.detection import _flatten, make_points, valid_points
    shapes = [level.class_logits.shape[-2:] for level in outputs]
    points, _ = make_points(shapes, outputs[0].class_logits.device)
    points_by_level = points.split([h*w for h,w in shapes])
    groups = []
    for level, (head, grid) in enumerate(zip(outputs, points_by_level), start=3):
        joint = (_flatten(head.class_logits).sigmoid() * _flatten(head.centerness_logits).sigmoid()).sqrt()[sample_index]
        pos, classes = torch.where((joint > threshold) & valid_points(grid, geometry)[:, None])
        scores = joint[pos, classes]
        if scores.numel() > 1000:
            scores, which = scores.topk(1000)
            pos, classes = pos[which], classes[which]
        ltrb = _flatten(head.distances)[sample_index, pos]
        boxes = geometry.boxes_to_original(torch.cat((grid[pos]-ltrb[:,:2], grid[pos]+ltrb[:,2:]), dim=-1))
        groups.append((as_np(boxes), as_np(scores), as_np(classes+1), as_np(pos), np.full(len(pos), level)))
    return tuple(np.concatenate(cols) for cols in zip(*groups))


def trace_image(image_id, rows, sample, outputs, geo, idx, result, cfg, class_names, iou):
    bb, ss, ll, points, levels = decode_pyramid(outputs, geo, idx, cfg["score_threshold"])
    cb, cs, cl = (as_np(result[k]) for k in ("boxes","scores","labels"))
    links = []
    for box, score, label in zip(cb,cs,cl):
        matches = np.flatnonzero((label == ll) & (ss == score) & np.all(bb == box, axis=1))
        if len(matches) != 1:
            raise RuntimeError(f"post-NMS box has {len(matches)} exact native candidates: {image_id}")
        links.append(matches[0])
    targets = as_np(sample["original_boxes"]).astype(np.float64)
    labels = as_np(sample["original_labels"])
    overlap = iou(targets,cb.astype(np.float64))
    for row in rows:
        name, g = row["class_name"], int(row["box_index"])
        label = class_names.index(name)+1
        gt_idx, pr_idx = np.flatnonzero(labels == label), np.flatnonzero(cl == label)
        assigned, _ = detect(gt_idx, pr_idx, overlap, cs)
        if row["status"] == "matched":
            j = assigned[g]
        else:
            j = pr_idx[overlap[g,pr_idx].argmax()]
            assert .1 <= overlap[g,j] < .5
        candidate = links[j]
        gt = targets[g]
        delta = np.array([float(row[k]) for k in ("edge_l","edge_t","edge_r","edge_b")])
        ledger_box = gt+delta*np.tile(gt[2:]-gt[:2], 2)
        xy_err = float(np.max(np.abs(ledger_box-cb[j])))
        score_err = abs(float(row["ref_score"])-float(cs[j]))
        iou_err = abs(float(row["ref_iou"])-float(overlap[g,j]))
        if xy_err > .02 or score_err > 1e-4 or iou_err > 1e-4:
            raise RuntimeError(f"cross-batch ledger mismatch {image_id} {g}: {xy_err} {score_err} {iou_err}")
        other = [k for k in gt_idx if k != g]
        yield dict(image_id=image_id, box_index=g, class_name=name, area_frac=float(row["area_frac"]), status=row["status"],
                   level=int(levels[candidate]), cell_index=int(points[candidate]), canonical_detection_index=int(j),
                   iou=float(overlap[g,j]), score=float(cs[j]), max_coord_drift_px=xy_err,
                   abs_score_drift=score_err, abs_iou_drift=iou_err,
                   best_other_same_class_gt_iou=max((float(overlap[k,j]) for k in other), default=0.),
                   assigned_to_other_gt=any(kk!=g and jj==j for kk,jj in assigned.items()))


@torch.inference_mode()
def main():
    here = Path(__file__).resolve().parent
    root = Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("--out",type=Path, default=here/"levels")
    argp.add_argument("--raw",type=Path, default=here/"output")
    argp.add_argument("--project",type=Path, default=root)
    argp.add_argument("--checkpoint",type=Path,default=here.parent/"epoch21_cloud_review/best_epoch21_model.pth")
    argp.add_argument("--vendor",type=Path,default=here.parent/"clean_plant3_local_replay/vendor")
    args = argp.parse_args()
    sys.path[:0] = [str(args.project/"基线（不包括权重）"/"_train"), str(args.vendor)]
    from data import VOCMultiTask,collate,split_ids
    from backbone import build_backbone
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads, VOC_CLASSES
    from metrics import box_iou
    assert sha(args.checkpoint)==NATIVE_SHA
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = weights["args"]
    model = MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(weights["model"],strict=True)
    del weights
    model.float().cuda().eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    meta = json.loads((args.raw/"meta.json").read_text(encoding="utf-8"))
    assert sha(args.raw/"det.csv")==meta["sha256"]["det"]
    with (args.raw/"det.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    image_ids = {row["image_id"] for row in rows if row["status"]=="localization"}
    train, official = split_ids(args.project/"VOCdataset", cfg["seed"],cfg["train_ratio"])
    assert image_ids <= set(train) and image_ids.isdisjoint(official)
    source = defaultdict(list)
    for row in rows:
        if row["image_id"] in image_ids and (row["status"]=="localization" or
                (row["status"]=="matched" and float(row["area_frac"]) < .05)):
            source[row["image_id"]].append(row)
    ds = VOCMultiTask(args.project/"VOCdataset",[i for i in train if i in image_ids],
                      train=False,canvas=cfg["canvas"],with_original=True)
    loader = torch.utils.data.DataLoader(ds,batch_size=2,num_workers=0,shuffle=False,collate_fn=collate)
    evidence = []
    for images,_,geos,samples in loader:
        heads = model(images.float().cuda(),geos)["detection"]
        predictions = model.heads.detection.predict(heads,geos,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for i, (geo, sample, pred) in enumerate(zip(geos,samples,predictions)):
            image_id = sample["image_id"]
            evidence.extend(trace_image(image_id, source[image_id],sample,heads,geo,i,pred,cfg,VOC_CLASSES,box_iou))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"boxes.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evidence[0]))
        w.writeheader()
        w.writerows(evidence)
    errors = [r for r in evidence if r["status"]=="localization"]
    small_errors = [r for r in errors if r["area_frac"] < .05]
    controls = [r for r in evidence if r["status"]=="matched"]
    assert len(errors)==34 and len(evidence)==sum(len(g) for g in source.values())
    def counts(group):
        return dict(sorted(Counter("P"+str(r["level"]) for r in group).items()))
    lookup = {(r["image_id"],int(r["box_index"])):r for r in rows}
    def p3_geometry(group):
        chosen = [lookup[r["image_id"],r["box_index"]] for r in group if r["level"]==3 and not r["assigned_to_other_gt"]]
        return dict(n=len(chosen), median_log_width=statistics.median(float(r["log_w"]) for r in chosen),
                    median_log_height=statistics.median(float(r["log_h"]) for r in chosen),
                    both_larger=sum(float(r["log_w"])>0 and float(r["log_h"])>0 for r in chosen))
    summary = dict(n_images=len(image_ids), n_localization=len(errors), by_level=counts(errors),
                   small_localization_by_level=counts(small_errors), small_success_same_images_by_level=counts(controls),
                   n_ref_assigned_other_gt=sum(r["assigned_to_other_gt"] for r in errors),
                   n_small_ref_assigned_other_gt=sum(r["assigned_to_other_gt"] for r in small_errors),
                   matched_small_p3_geometry=p3_geometry(controls),
                   localized_small_p3_excluding_competing_gt_geometry=p3_geometry(small_errors),
                   max_drift={k:max(r[k] for r in evidence) for k in ("max_coord_drift_px","abs_score_drift","abs_iou_drift")},
                   source_sha256=sha(Path(__file__)), raw_sha256=sha(args.raw/"det.csv"), weights_sha256=NATIVE_SHA,
                   gpu=torch.cuda.get_device_name(), batch=2, verified_pre_nms_unique_exact_coordinates_scores_classes=True)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
