"""Fit one multiplicative edit of FCOS P3 scale on train A and apply its guard on B."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PARAM = "heads.detection.scales"
SHIFTS = (0, -1, 1, -2, 2)  # Relative percentage change in scale, independent of validation.


def delta_for(scale, percent):
    if not percent:
        return {}
    delta = torch.zeros_like(scale, device="cpu")
    old = scale.detach().cpu()
    delta[0] = old[0] * (1. + percent / 100.) - old[0]
    return {PARAM: delta}


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def score_image(pred, truth, box_iou):
    """Image-local ownership in native score order, plus per-prediction TP flags."""
    truth_indices = np.full(len(pred["labels"]), -1, dtype=int)
    for label in np.unique(truth["labels"]):
        boxes = np.flatnonzero(truth["labels"] == label)
        candidates = np.flatnonzero(pred["labels"] == label)
        overlaps = box_iou(pred["boxes"][candidates], truth["boxes"][boxes])
        used = set()
        for i in np.argsort(-pred["scores"][candidates], kind="stable"):
            j = int(np.argmax(overlaps[i]))
            if overlaps[i, j] >= .50 and j not in used:
                used.add(j)
                truth_indices[candidates[i]] = boxes[j]
    return truth_indices


def yields(ids, rows, matched, original):
    active = {i for i, data in rows.items() if ids(data)}
    now, old = active & matched, active & original
    return dict(total=len(active), matched=len(now), recall=len(now)/len(active) if active else None,
                gained=len(now-old), lost=len(old-now), net=len(now)-len(old))


def score(records, rows, matched, baseline_matches, names):
    from metrics import voc_ap
    scores, labels, correct = (np.concatenate([r[k] for r in records]) for k in range(3))
    per_class = {}
    cls_numbers = range(1, len(names)+1)
    for c in cls_numbers:
        total = sum(v[0] == c for v in rows.values())
        keep = np.flatnonzero(labels == c)
        order = keep[np.argsort(-scores[keep], kind="stable")]
        tp = np.cumsum(correct[order])
        recall = tp/max(1,total)
        precision = tp/np.arange(1,1+len(tp))
        per_class[names[c-1]] = float(voc_ap(recall,precision)) if total else 0.
    result = {}
    plant = names.index("pottedplant") + 1
    for name in ("all", "excluding_plant"):
        sizes = {}
        filtered = {k:v for k,v in rows.items() if name == "all" or v[0] != plant}
        for group, (low, high) in {"all":(0,2),"tiny":(0,.005),"small":(0,.05),
                                    "medium":(.05,.20),"large":(.20,2)}.items():
            sizes[group] = yields(lambda row: low <= row[1] < high, filtered, matched, baseline_matches)
        aps = [ap for c,ap in per_class.items() if name == "all" or c != "pottedplant"]
        result[name] = dict(mAP50=float(np.mean(aps)), sizes=sizes)
    result["ap_by_class"] = per_class
    result["gained_box_ids"] = sorted([list(k) for k in matched-baseline_matches])
    result["lost_box_ids"] = sorted([list(k) for k in baseline_matches-matched])
    return result


@torch.inference_mode()
def collect(model, loader, cfg, shifts, phase):
    from metrics import box_iou, detection_map
    from voc_heads import VOC_CLASSES
    from voc_heads.assignment import STRIDES
    head = model.heads.detection
    device = head.scales.device
    old = head.scales.detach().clone()
    corrected = {q:old[0]+delta_for(old,q)[PARAM][0].to(device) if q else old[0] for q in shifts}
    matches = {q:set() for q in shifts}
    records = {q:[] for q in shifts}
    all_objects = {}
    image_ids = []
    for batch_idx, (images, _, geos, samples) in enumerate(loader):
        raw_outputs = []
        handle = head.regressor.register_forward_hook(lambda module, args, out: raw_outputs.append(out))
        try:
            outputs = head(model.backbone(images.to(device).float()))
        finally:
            handle.remove()
        assert len(raw_outputs) == len(outputs) == 5
        raw = raw_outputs[0].float()
        del raw_outputs
        truths = []
        for s in samples:
            truth = {"boxes": numpy(s["original_boxes"]), "labels": numpy(s["original_labels"])}
            truths.append(truth)
            img = s["image_id"]
            image_ids.append(img)
            # Use exact original VOC pixel edges for bins, as used in the training audit.
            b = np.rint(truth["boxes"]).astype(np.int64)
            frac = (b[:,2:]-b[:,:2]).prod(1)/np.prod(s["original_size"])
            for idx, (c, a) in enumerate(zip(truth["labels"],frac)):
                all_objects[img,idx] = int(c),float(a)
        for q in shifts:
            distance = F.softplus(raw * corrected[q]).clamp_min(1e-6) * STRIDES[0]
            if not q:
                assert torch.equal(distance,outputs[0].distances)
            variant = (outputs[0]._replace(distances=distance), *outputs[1:])
            predictions = head.predict(variant,geos,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
            check_pred = []
            batch_gt = {}
            for s,pred,truth in zip(samples,predictions,truths):
                pred = {k:numpy(v) for k,v in pred.items()}
                correct = score_image(pred,truth,box_iou)
                img = s["image_id"]
                matches[q].update((img,int(i)) for i in correct if i >= 0)
                records[q].append((pred["scores"],pred["labels"],correct>=0))
                if batch_idx == 0:
                    check_pred.append(pred)
                    batch_gt.update({(img,i):all_objects[img,i] for i in range(len(truth["labels"]))})
            if batch_idx == 0:
                official, _ = detection_map(check_pred,truths)
                custom = score(records[q], batch_gt, matches[q], matches[q], list(VOC_CLASSES))
                assert abs(official - custom["all"]["mAP50"]) < 1e-12
        if batch_idx % 20 == 0:
            print("DET10",phase,len(image_ids),"images",flush=True)
    assert len(set(image_ids)) == len(image_ids) and torch.equal(old,head.scales)
    result = {q:score(records[q],all_objects,matches[q],matches[0],list(VOC_CLASSES)) for q in shifts}
    for q,r in result.items():
        s = r["all"]["sizes"]
        r["guard"] = bool(s["small"]["net"]>0 and s["medium"]["net"]>=0 and s["large"]["net"]>=0
                          and r["all"]["mAP50"]>=result[0]["all"]["mAP50"]-1e-12)
    return result,image_ids


def run(model, loader_a, loader_b, cfg, out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True,parents=True)
    a,ids_a = collect(model,loader_a,cfg,SHIFTS,"A")
    def rank(q):
        r = a[q]
        return (int(r["guard"]),r["all"]["sizes"]["small"]["net"],r["all"]["mAP50"],-abs(q),-q)
    locked = max((q for q in SHIFTS if q), key=rank)
    rule = ("Rank the four nonidentity candidates on A by passing guard, small net matched, mAP50, "
            "smallest absolute change, then prefer decreasing scale. Use that single locked nonzero "
            "for diagnostic ablation. Accept for adoption only if both A and B guards pass. "
            "Guard: strictly positive net matched for area <5%, no loss of medium or large matched "
            "and all-class VOC mAP50 not lower (tolerance 1e-12).")
    lock = dict(split="A", candidate_percent=locked, rules=rule, scores=a, ids=ids_a)
    (out/"det10_A_lock.json").write_text(json.dumps(lock,indent=2,allow_nan=False),encoding="utf-8")
    b,ids_b = collect(model,loader_b,cfg,(0,locked),"B")
    assert set(ids_a).isdisjoint(ids_b)
    accepted = bool(a[locked]["guard"] and b[locked]["guard"])
    report = dict(train_A_n=len(ids_a),train_B_n=len(ids_b),choice_rule=rule,base_scale=float(model.heads.detection.scales[0].detach()),
                  diagnostic_percent=locked,adopted_percent=locked if accepted else 0,accepted=accepted,
                  scores_A=a,scores_B=b,train_B_ids=ids_b)
    (out/"det10.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    diagnostic = delta_for(model.heads.detection.scales,locked)
    return dict(diagnostic_delta=diagnostic,accepted_delta=diagnostic if accepted else {},report=report)
