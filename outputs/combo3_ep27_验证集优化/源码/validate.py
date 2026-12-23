"""Re-run the actual one-pass model on 315 validation images, then independently score the exported format."""
import argparse
import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image

from cache_raw import setup
from evaluation import (DATA, METRICS, NAMES, OUT, WEIGHT, ap_for_boxes, average_f1,
                        confusion, mask_scores, match_one_image, quantize_boxes, save_csv, save_json, validation_groups)
from fusion import val_ids
from inference import extract_batch, postprocess, preprocess, model_required
from quality import load_models
from run_combo3 import SHA256, load_model
from voc_kd_inputs.data import VOCMultiTask, split_ids
from voc_kd_inputs.metrics import detection_map


def on_disk_box(record, shape):
    boxes,keep = quantize_boxes(record["boxes"],shape)
    order = np.argsort(-record["scores"],kind="stable")
    order = order[keep[order]]
    scores = np.asarray([float(format(s, ".9g")) for s in record["scores"][order]])
    return {"boxes":boxes[order], "scores":scores, "labels":record["labels"][order]}


def validation_truth(ids):
    ds = VOCMultiTask(str(DATA),ids,train=False,canvas=512,with_original=True)
    cls,det,masks=[],[],[]
    for r in ds:
        cls.append(r["class_labels"].numpy())
        det.append({"boxes":r["original_boxes"].numpy(),"labels":r["original_labels"].numpy()})
        masks.append(r["original_mask"].numpy())
    return np.stack(cls),det,masks


def subset(values,idx):
    return [values[k] for k in idx]


def summarize(truth, predicted, groups, title, *, check=False):
    labels, gt, masks = truth
    continuous = [{k:rec[k] for k in ("boxes","scores","labels")} for rec in predicted]
    integer = [on_disk_box(rec,mask.shape) for rec,mask in zip(predicted,masks,strict=True)]
    int_truth = [{"labels":r["labels"],"boxes":np.round(r["boxes"])} for r in gt]
    classification = np.stack([r["class_present"] for r in predicted])
    matrices = np.stack([confusion(r["mask"],t) for r,t in zip(predicted,masks,strict=True)])
    matches = [match_one_image(a,b) for a,b in zip(continuous,gt,strict=True)]
    results=[]
    detail=[]
    for g,idx in groups.items():
        f1s = average_f1(classification[idx],labels[idx])
        aps = ap_for_boxes(subset(continuous,idx),subset(gt,idx))
        miou, per_iou = mask_scores(matrices[idx].sum(0))
        macro = float(f1s.mean())
        mean = (macro+aps.mean()+miou)/3
        ap_voc = ap_for_boxes(subset(integer,idx),subset(int_truth,idx),unmatched=True)
        ap75 = ap_for_boxes(subset(continuous,idx),subset(gt,idx),threshold=.75)
        if g=="all" and check:
            original_ap,original_classes=detection_map(continuous,gt)
            np.testing.assert_allclose(aps,original_classes,rtol=0,atol=1.e-10)
        small,total,s_hits,crowd,c_hits,recall = 0,0,0,0,0,0
        for i in idx:
            boxes = gt[i]["boxes"]
            hit = matches[i][matches[i]>=0]
            small_gt = (boxes[:,2:]-boxes[:,:2]).prod(1)*(512/max(masks[i].shape))**2<1024
            small += int(small_gt.sum())
            total += len(boxes)
            s_hits += int(small_gt[hit].sum())
            recall += len(hit)
            if len(boxes)>=4:
                crowd += len(boxes)
                c_hits += len(hit)
        results.append({"recipe":title,"group":g,"images":len(idx),"macro_f1":macro,
                        "mAP50":float(aps.mean()),"mIoU":float(miou),"mean":float(mean),
                        "export_AP50":float(ap_voc.mean()),"export_mean":float((macro+ap_voc.mean()+miou)/3),
                        "AP75":float(ap75.mean()),"small_hits":s_hits,"small_gt":small,
                        "dense_hits":c_hits,"dense_gt":crowd,"matched":recall,"targets":total})
        if g=="all":
            for c,label in enumerate(["background"]+NAMES):
                detail.append({"recipe":title,"class":label,"F1":f1s[c-1] if c else "",
                               "AP50":aps[c-1] if c else "","AP75":ap75[c-1] if c else "",
                               "export_AP50":ap_voc[c-1] if c else "","IoU":per_iou[c]})
    return results,detail


def run_size(model, plans, ids, size, models, *, test=False):
    start = time.monotonic()
    base = DATA / ("test/test_images" if test else "trainval/trainval_images")
    outputs = {k:{"native":[],"joint":[]} for k in plans}
    for offset in range(0,len(ids),4):
        samples = [preprocess(base/f"{image_id}.jpg",size) for image_id in ids[offset:offset+4]]
        raw = extract_batch(model,samples)
        values = postprocess(raw,plans,models,torch.device("cuda"))
        for name,result in values.items():
            for mode in ("native","joint"):
                outputs[name][mode].extend(result[mode])
        n=offset+len(samples)
        if n==len(ids) or n%256==0:
            print(f"{size}: {n}/{len(ids)} on {list(plans)} ({time.monotonic()-start:.1f}s)",flush=True)
    return outputs


def main():
    setup()
    plans=json.loads((OUT/"validation_candidates.json").read_text(encoding="utf-8"))
    plans["hard050"]={"size":512}
    ids=val_ids()
    assert ids==split_ids(DATA)[1]
    groups=validation_groups(ids)
    truth=validation_truth(ids)
    model,_=load_model(WEIGHT,torch.device("cuda"))
    quality=load_models()
    summary,detail=[],[]
    for size in (576,544,512,608,480):
        selected={k:v for k,v in plans.items() if v["size"]==size}
        results = run_size(model,selected,ids,size,quality)
        for name,pair in results.items():
            for mode in ("native","joint"):
                scores,classes=summarize(truth,pair[mode],groups,name,check=True)
                summary.extend({**r,"mode":mode} for r in scores)
                detail.extend({**r,"mode":mode} for r in classes)
                if mode=="joint":
                    f=scores[-1]
                    print(name, *(round(f[k],6) for k in (*METRICS,"export_mean")),flush=True)
        del results
        save_csv(OUT/"validation_actual.csv",summary)
        save_csv(OUT/"validation_by_class.csv",detail)
    print("All 315-image comparisons independently verified.",flush=True)


if __name__=="__main__":
    main()
