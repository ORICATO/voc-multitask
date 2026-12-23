"""Verify score reproduction and output invariance on the 315 validation images only."""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cache_raw import setup
from calibrate import NAMES, ROOT, save_json, save_table, run as calibrate
from inference import extract_batch, postprocess, preprocess, model_required
from predict_one import load_weights
from prepare_validation import original_labels
from run_combo3 import SHA256
from voc_kd_inputs.metrics import macro_f1, detection_map, mean_iou


def annotation(folder, sid):
    root=ET.parse(folder/"trainval_annotations"/f"{sid}.xml").getroot()
    boxes, classes=[],[]
    for obj in root.findall("object"):
        x1,y1,x2,y2=[int(obj.findtext("bndbox/"+field)) for field in ("xmin","ymin","xmax","ymax")]
        boxes.append([x1-1,y1-1,x2,y2])
        classes.append(NAMES.index(obj.findtext("name"))+1)
    with Image.open(folder/"trainval_segmentations"/f"{sid}.png") as file:
        mask=np.asarray(file,dtype=np.uint8).copy()
    return {"boxes":np.array(boxes,dtype=np.float32).reshape(-1,4),"labels":np.array(classes,dtype=int)},mask


def digest(record, fields):
    h=hashlib.sha256()
    for field in fields:
        data=np.ascontiguousarray(record[field])
        h.update(str((data.dtype,data.shape)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def read_plans():
    plans={k:json.loads((ROOT/f"{k}.json").read_text(encoding="utf-8")) for k in ("A","B","C")}
    for key,plan in plans.items():
        normalized={**plan,"classification":{**plan["classification"],"thresholds":[.55]*20}}
        assert normalized==plans["A"] and len(plan["classification"]["thresholds"])==20
    assert not model_required(plans)
    return plans


def rebuild(dataset, model, device):
    """Recreate all calibration inputs from the original weights and validation IDs."""
    ids=(ROOT/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    assert len(ids)==len(set(ids))==315
    plan=json.loads((ROOT/"A.json").read_text(encoding="utf-8"))
    assert plan["size"]==512 and not model_required({"A":plan})
    scores=[]
    for start in range(0,len(ids),4):
        samples=[preprocess(dataset/"trainval"/"trainval_images"/f"{sid}.jpg",512)
                 for sid in ids[start:start+4]]
        result=postprocess(extract_batch(model,samples),{"A":plan},{},device)
        scores.extend(item["class_probabilities"] for item in result["A"]["joint"])
    np.savez(ROOT/"validation_inputs.npz", ids=ids, scores=scores, truth=original_labels(dataset,ids))
    calibrate()


def main(args):
    setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_weights(args.checkpoint,device).eval()
    if args.rebuild:
        rebuild(args.dataset, model, device)
    with np.load(ROOT/"validation_inputs.npz",allow_pickle=False) as file:
        ids=file["ids"].tolist()
        scores=file["scores"]
        truth=file["truth"]
    assert ids==(ROOT/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(ids))==315
    np.testing.assert_array_equal(original_labels(args.dataset,ids),truth)
    plans=read_plans()
    passes=[]
    hook=model.backbone.register_forward_hook(lambda m,x,y:passes.append(len(x[0])))
    pairs={key:[] for key in plans}
    boxes, masks, true_boxes, true_masks, check=[],[],[],[],[]
    source=args.dataset/"trainval"
    max_error=0.
    for start in range(0,len(ids),4):
        names=ids[start:start+4]
        batch=[preprocess(source/"trainval_images"/f"{sid}.jpg",512) for sid in names]
        result=postprocess(extract_batch(model,batch),plans,{},device)
        for i,sid in enumerate(names):
            reference=result["A"]["joint"][i]
            true_box,true_mask=annotation(source,sid)
            true_boxes.append(true_box)
            true_masks.append(true_mask)
            boxes.append(reference)
            masks.append(reference["mask"])
            max_error=max(max_error,float(np.max(np.abs(reference["class_probabilities"]-scores[start+i]))))
            np.testing.assert_allclose(reference["class_probabilities"],scores[start+i],atol=1.e-6,rtol=0.)
            for key,plan in plans.items():
                item=result[key]["joint"][i]
                for field in ("class_probabilities","boxes","labels","scores","mask"):
                    np.testing.assert_array_equal(item[field],reference[field])
                expected=scores[start+i]>=np.asarray(plan["classification"]["thresholds"])
                np.testing.assert_array_equal(item["class_present"],expected)
                pairs[key].append(item["class_present"])
            check.append({"图像ID":sid,"三组分类分数相同":True,"三组坐标类别分数相同":True,"三组掩膜相同":True,
                          "框数量":len(reference["boxes"]),"检测SHA256":digest(reference,("boxes","labels","scores")),
                          "掩膜SHA256":digest(reference,("mask",))})
        if start%80==0 or start+len(names)==315:
            print(start+len(names),"/315 verified",flush=True)
    hook.remove()
    assert sum(passes)==315 and len(passes)==79
    ap,_=detection_map(boxes,true_boxes)
    iou,_=mean_iou(masks,true_masks)
    baseline=macro_f1(np.array(pairs["A"]),truth)
    np.testing.assert_allclose([baseline,ap,iou],[.9513916350739672,.8356277001217984,.8497304331781296],
                               atol=1.e-6,rtol=0)
    calibration=json.loads((ROOT/"calibration.json").read_text(encoding="utf-8"))
    pairs["B_OOF"]=np.array(calibration["oof"]).astype(bool)
    rows=[]
    for name,predictions in pairs.items():
        f1=macro_f1(np.array(predictions),truth)
        m=calibration["stats"][name]
        assert abs(f1-m["macro_f1"])<1.e-10
        score=(f1+ap+iou)/3
        diff=score-(baseline+ap+iou)/3
        assert abs(diff-(f1-baseline)/3)<1.e-12
        row={"方案":name,"图像数":315,"Macro-F1":f1,"mAP50":ap,"mIoU":iou,"综合分":score,
             "相对A综合分变化_百分点":100*diff,**{k:m[k] for k in ("TP","FP","FN")}}
        rows.append(row)
        print(row,flush=True)
    save_table("三组验证成绩.csv",rows)
    save_table("逐图一致性核验.csv",check)
    save_json("verification.json",{"checkpoint_sha256":SHA256,"model":str(device),"n_images":sum(passes),
                                "backbone_batches":len(passes),"max_score_replay_error":max_error,
                                "identical_box_geometry_class_confidence_and_segmentation":len(check),
                                "additional_models":False,"scores":rows})
    save_json("selected.json",{"checkpoint_sha256":SHA256,"plans":plans})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--rebuild",action="store_true",help="Recompute validation scores and calibrate before verification")
    main(parser.parse_args())
