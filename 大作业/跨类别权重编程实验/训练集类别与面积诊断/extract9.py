"""Export native predictions versus ground truth from the epoch-21 training partition."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch


NATIVE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
SHARED = ["image_id", "class_name"]
UNIT = SHARED + ["box_index", "area_frac"]
PIXELS = ["gt_px", "bg_px", "correct_px", "wrong_fg_px"]
FIELDS = {
    "cls": SHARED + ["label", "prob", "pred", "max_box_frac", "miss", "localized_score"],
    "det": UNIT + ["x1", "y1", "x2", "y2", "status", "best_same_iou", "matched_iou",
                   "best_other_iou", "ref_iou", "ref_score", "dx", "dy", "log_w", "log_h",
                   "edge_l", "edge_r", "edge_t", "edge_b"],
    "seg": UNIT + PIXELS,
    "seg_image": SHARED + ["max_box_frac"] + PIXELS + [
        "ambiguous_px", "outside_px", "reverse_bg_px", "gt_background_px"],
}


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cli():
    cloud = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
    project = (Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业")
    staging = Path(__file__).resolve().parent.parent
    win = os.name == "nt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--ids", type=Path, help="Optional text file, one training ID per line")
    parser.add_argument("--limit", type=int, help="First N chosen training IDs for a smoke run")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=2 if win else 8)
    parser.add_argument("--threads", type=int, help="Optional CPU thread limit")
    parser.add_argument("--data", type=Path, default=project/"VOCdataset" if win else Path(os.environ.get("VOC_RUN_DATA", "/workspace/test_3/VOCdataset")))
    parser.add_argument("--train-code", type=Path, default=project/"基线（不包括权重）"/"_train" if win else cloud/"_train")
    parser.add_argument("--vendor", type=Path, default=staging/"clean_plant3_local_replay"/"vendor" if win else cloud/"baseline_deps")
    parser.add_argument("--checkpoint", type=Path, default=staging/"epoch21_cloud_review"/"best_epoch21_model.pth" if win else cloud/"best_epoch21_model.pth")
    return parser.parse_args()


def as_np(tensor):
    return tensor.detach().cpu().numpy()


def counts(mask, pred, c):
    total = int(mask.sum())
    bg = int(((pred == 0) & mask).sum())
    right = int(((pred == c) & mask).sum())
    return dict(gt_px=total, bg_px=bg, correct_px=right, wrong_fg_px=total-bg-right)


def detect(gt_ids, pred_ids, overlaps, scores):
    """Image-local specialization of metrics.detection_map's same-class VOC matching."""
    iou = overlaps[np.ix_(gt_ids, pred_ids)]
    matched = {}
    if not len(gt_ids) or not len(pred_ids):
        return matched, 0.
    for pos in np.argsort(-scores[pred_ids], kind="stable"):
        k = int(iou[:, pos].argmax())
        if iou[k, pos] >= .5 and gt_ids[k] not in matched:
            matched[gt_ids[k]] = pred_ids[pos]
    capable = iou.max(axis=0) >= .5
    return matched, float(scores[pred_ids[capable]].max()) if capable.any() else 0.


def det_row(common, g, pred_ids, other, matched, overlaps, boxes, pred_boxes, scores):
    b = boxes[g]
    closest = int(pred_ids[overlaps[g, pred_ids].argmax()]) if len(pred_ids) else None
    best = float(overlaps[g, closest]) if closest is not None else 0.
    if g in matched:
        status = "matched"
    elif best >= .5:
        status = "competition"
    elif best >= .1:
        status = "localization"
    else:
        status = "uncovered"
    row = {**common, **dict(zip(("x1","y1","x2","y2"), b)), "status":status,
           "best_same_iou":best, "matched_iou":float(overlaps[g,matched[g]]) if g in matched else "",
           "best_other_iou":float(overlaps[g,other].max()) if len(other) else 0.}
    if best >= .1:
        ref = matched.get(g, closest)
        p = pred_boxes[ref]
        wh = b[2:]-b[:2]
        l,t,r,d = (p-b)/np.tile(wh,2)
        lw,lh = np.log((p[2:]-p[:2])/wh)
        row.update(ref_iou=float(overlaps[g,ref]), ref_score=float(scores[ref]), dx=(l+r)/2, dy=(t+d)/2,
                   log_w=lw, log_h=lh, edge_l=l, edge_r=r, edge_t=t, edge_b=d)
    return row


def analyze_image(sample, item, classes, threshold, box_iou):
    result = {k:[] for k in FIELDS}
    image_id = sample["image_id"]
    h,w = sample["original_size"]
    boxes = as_np(sample["original_boxes"]).astype(np.float64)
    # Original edges are integer XML boundaries. Recover them explicitly for pixel ownership and area.
    edges = np.rint(boxes).astype(int)
    if not np.allclose(boxes, edges, atol=.0002, rtol=0):
        raise ValueError(f"Fractional GT pixel edges for {image_id}")
    areas = np.prod(edges[:,2:]-edges[:,:2], axis=1)/(w*h)
    assert (areas > 0).all() and (areas <= 1).all()
    labels = as_np(sample["original_labels"])
    truth = as_np(sample["class_labels"])
    probs = as_np(item["class_probabilities"])
    decisions = as_np(item["class_present"]).astype(bool)
    assert np.array_equal(decisions, probs >= threshold)
    targets = as_np(sample["original_mask"])
    pm = as_np(item["mask"])
    assert targets.shape == pm.shape == (h,w)
    assert ((targets<=20)|(targets==255)).all() and (pm<=20).all()
    gt_hist = np.bincount(targets.ravel(),minlength=256)
    valid = targets != 255
    flat = targets[valid].astype(np.int32)*21 + pm[valid]
    cm = np.bincount(flat, minlength=441).reshape(21,21)
    pred_labels = as_np(item["labels"])
    pred_boxes = as_np(item["boxes"]).astype(np.float64)
    scores = as_np(item["scores"])
    overlaps = box_iou(boxes, pred_boxes)
    for c, name in enumerate(classes,1):
        gt_ids = np.flatnonzero(labels == c)
        pred_ids = np.flatnonzero(pred_labels == c)
        other = np.flatnonzero(pred_labels != c)
        common = dict(image_id=image_id, class_name=name)
        max_frac = float(areas[gt_ids].max()) if len(gt_ids) else ""
        matched, localized_score = detect(gt_ids, pred_ids, overlaps, scores)
        label = int(truth[c-1])
        pos = bool(decisions[c-1])
        result["cls"].append(dict(**common, label=label, prob=float(probs[c-1]), pred=int(pos),
                                  max_box_frac=max_frac, miss=int(label==1 and not pos), localized_score=localized_score))
        total=int(gt_hist[c])
        bg=int(cm[c,0])
        right=int(cm[c,c])
        sr=dict(**common,max_box_frac=max_frac,gt_px=total,bg_px=bg,correct_px=right,
                wrong_fg_px=total-bg-right, ambiguous_px=0,outside_px=total,
                reverse_bg_px=int(cm[0,c]),gt_background_px=int(gt_hist[0]))
        if len(gt_ids):
            coverage = np.zeros((h,w),np.uint16)
            for g in gt_ids:
                x1,y1,x2,y2 = edges[g]
                coverage[y1:y2,x1:x2] += 1
            semantic = targets == c
            sr["ambiguous_px"] = int((semantic & (coverage>1)).sum())
            sr["outside_px"] = int((semantic & (coverage==0)).sum())
            owned = semantic & (coverage == 1)
            exclusive = 0
            for g in gt_ids:
                unit = dict(**common,box_index=int(g),area_frac=float(areas[g]))
                result["det"].append(det_row(unit,g,pred_ids,other,matched,overlaps,boxes,pred_boxes,scores))
                x1,y1,x2,y2 = edges[g]
                crop=np.s_[y1:y2,x1:x2]
                pixels = counts(owned[crop],pm[crop],c)
                result["seg"].append({**unit,**pixels})
                exclusive += pixels["gt_px"]
            assert exclusive + sr["ambiguous_px"] + sr["outside_px"] == total
        result["seg_image"].append(sr)
    return result


@torch.inference_mode()
def main():
    args = cli()
    sys.path[:0] = [str(args.train_code),str(args.train_code/"vendor"),str(args.vendor)]
    from backbone import build_backbone
    from data import VOCMultiTask,collate,split_ids
    from metrics import box_iou
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads,VOC_CLASSES
    checkpoint_hash = sha(args.checkpoint)
    assert checkpoint_hash == NATIVE_SHA
    weights = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    assert weights["epoch"] == 20
    cfg=weights["args"]
    train, official = split_ids(args.data,cfg["seed"],cfg["train_ratio"])
    assert len(set(train))==len(train)==1258 and len(set(official))==315 and not set(train).intersection(official)
    ids = args.ids.read_text(encoding="utf-8-sig").split() if args.ids else train
    if args.limit is not None:
        assert args.limit > 0
        ids = ids[:args.limit]
    assert ids and len(ids)==len(set(ids)) and set(ids)<=set(train) and args.batch>0
    dataset = VOCMultiTask(args.data,ids,train=False,canvas=cfg["canvas"],with_original=True)
    loader = torch.utils.data.DataLoader(dataset,batch_size=args.batch,num_workers=0,shuffle=False,collate_fn=collate)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(weights["model"],strict=True)
    del weights
    model.to(args.device).float().eval().requires_grad_(False)
    args.out.mkdir(exist_ok=True,parents=True)
    seen=[]
    counts_by_file = Counter()
    print("TRAIN_DIAGNOSTICS_START",len(ids),args.device,args.batch,flush=True)
    with ExitStack() as stack:
        writers = {}
        for k,v in FIELDS.items():
            path = args.out/(k+".csv")
            stream = stack.enter_context(path.open("x",encoding="utf-8",newline=""))
            writers[k] = csv.DictWriter(stream,fieldnames=v)
            writers[k].writeheader()
        for step,(images,_,geos,samples) in enumerate(loader):
            outputs = model(images.to(args.device).float(),geos)
            items = model.heads.predict(outputs,geos,class_threshold=cfg["class_threshold"],
                                        score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
            for sample,item in zip(samples,items,strict=True):
                result = analyze_image(sample,item,VOC_CLASSES,cfg["class_threshold"],box_iou)
                for k,rows in result.items():
                    writers[k].writerows(rows)
                    counts_by_file[k]+=len(rows)
                seen.append(sample["image_id"])
            del outputs,items
            if step%5==0 or len(seen)==len(ids):
                print("PROGRESS",len(seen),len(ids),flush=True)
    assert seen==ids and counts_by_file["seg_image"]==counts_by_file["cls"]==len(ids)*20
    assert counts_by_file["seg"]==counts_by_file["det"]
    meta = dict(epoch=21,checkpoint_sha256=checkpoint_hash,inputs=str(args.data),train_partition_n=len(train),
                official_partition_excluded_n=len(official),ids=ids,classes=VOC_CLASSES,batch=args.batch,
                device=str(args.device),torch=str(torch.__version__),precision="FP32",
                gpu=torch.cuda.get_device_name(torch.device(args.device)) if str(args.device).startswith("cuda") else None,
                settings={k:cfg[k] for k in ["canvas","class_threshold","score_threshold","nms_iou","seed","train_ratio"]},
                file_rows=counts_by_file,sha256={k:sha(args.out/(k+".csv")) for k in FIELDS},source_sha256=sha(Path(__file__)),
                segmentation_unit="Full semantic class pixels per image, except void=255. Per-box rows are a subset: class pixels inside exactly one same-class GT box.",
                cls_area="Largest same-class GT box fraction per image. Empty if no GT box.",
                det_unit="All XML GT boxes, including difficult as in course scorer. Same-class post-NMS boxes in score order matched to best GT at IoU >= .5 without reuse. Unmatched: competition if max IoU >= .5, localization if .1 <= max IoU < .5, uncovered otherwise. Reference box for residuals = actual match, else highest IoU if >= .1.",
                offsets="dx,dy are signed center residuals / GT width,height; log_w/log_h = log(pred dimension / GT dimension); edge residuals = (pred edge-GT edge)/GT dimension. GT coords are 0-based continuous xyxy.")
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    print("TRAIN_DIAGNOSTICS_DONE",dict(counts_by_file),flush=True)


if __name__=="__main__":
    main()
