"""Fit three fixed grids of inference rules on development, then confirm one recipe."""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import overall_rules as rules

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
DATA = Path(os.environ.get("VOC_RUN_DATA", "/workspace/test_3/VOCdataset"))
PREV = ROOT / "clean_plant3_20261205"
TRAIN_CODE = Path(os.environ.get("VOC_TRAIN_CODE", ROOT / "_train"))
sys.path.extend(map(str, (TRAIN_CODE, TRAIN_CODE/"vendor", ROOT/"baseline_deps", PREV)))
from backbone import build_backbone
from data import VOCMultiTask, collate, split_ids
from evaluation import _largest_plant_fraction
from metrics import confusion_matrix, detection_map, macro_f1
from model import MultiTaskModel
from voc_heads import MultiTaskHeads, VOC_CLASSES

WEIGHTS = PREV / "round4_extra_20261205_080627_fuixw40y/output/extra_edited.pt"
WEIGHTS_SHA = "ba461140d3f69a518f40ef41a4b1f804b9463a33890a3477e886adf676906d97"
SPLIT_FILE = PREV / "results/split.json"
SPLIT_SHA = "59360cac30ee724ff27749445454921bd64e8206aa37a830593dc57270b60b2a"
OUT = HERE / "output"
PLANT = 15
IDENTITY = {task: "identity" for task in ("cls","det","seg")}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(name, value):
    dest = OUT / name
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(dest)


def save_rows(tag, rows):
    dest = OUT / (tag+".jsonl")
    tmp = dest.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(dest)


def as_numbers(tensor):
    return tensor.detach().cpu().tolist()


def record(item, sample, seg_sample, geo, grid):
    ctx = rules.prepare(item, seg_sample, geo)
    truth = {"boxes": sample["original_boxes"].cpu().numpy(), "labels": sample["original_labels"].cpu().numpy()}
    fraction = _largest_plant_fraction(truth,sample["original_size"])
    row = {
        "id":sample["image_id"], "class_labels":as_numbers(sample["class_labels"]),
        "class_probabilities":as_numbers(item["class_probabilities"]),
        "small":bool(sample["class_labels"][PLANT] == 1 and fraction is not None and fraction < .05),
        "max_gt_plant_fraction":fraction, "boxes":as_numbers(item["boxes"]),
        "box_classes":as_numbers(item["labels"]), "gt_boxes":truth["boxes"].tolist(),
        "gt_classes":truth["labels"].tolist(), "cls":{}, "det":{}, "seg":{},
    }
    plant_boxes = item["scores"][item["labels"]==PLANT+1]
    plant_decision = row["class_probabilities"][PLANT] >= .5 or bool((plant_boxes >= .5).any())
    for key in grid["cls"]:
        values = rules.apply_cls(ctx,key)
        assert values.shape == (20,) and values.dtype == torch.bool
        row["cls"][key] = as_numbers(values)
        assert row["cls"][key][PLANT] == plant_decision
    for key in grid["det"]:
        scores = rules.apply_det(ctx,key)
        assert scores.shape == item["scores"].shape and torch.isfinite(scores).all()
        if key == "identity":
            assert torch.equal(scores,item["scores"])
        row["det"][key] = as_numbers(scores)
    gt = sample["original_mask"].cpu().numpy()
    for key in grid["seg"]:
        pred = rules.apply_seg(ctx,key)
        if key == "identity":
            assert torch.equal(pred,item["mask"])
        mat = confusion_matrix([pred.cpu().numpy()],[gt]).ravel()
        idx = np.flatnonzero(mat)
        row["seg"][key] = [idx.tolist(),mat[idx].tolist()]
    return row


@torch.inference_mode()
def collect(model,cfg,ids,grid,tag):
    ds = VOCMultiTask(DATA,ids,train=False,canvas=cfg["canvas"],with_original=True)
    loader = DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,collate_fn=collate)
    rows = []
    sizes = []
    hook = model.backbone.register_forward_hook(lambda m,x,y: sizes.append(int(x[0].shape[0])))
    try:
        with torch.autocast("cuda",enabled=False):
            for images,_,geometry,samples in loader:
                outputs = model(images.cuda().float(),geometry)
                items = model.heads.predict(outputs,geometry,class_threshold=.5,
                    score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
                assert len(items)==len(geometry)==len(samples)
                for i,(item,sample,geo) in enumerate(zip(items,samples,geometry)):
                    rows.append(record(item,sample,outputs["segmentation"][i],geo,grid))
                print("FORWARD",tag,len(sizes),len(rows),flush=True)
    finally:
        hook.remove()
    assert [r["id"] for r in rows] == list(ids) and sizes == [len(ids[i:i+8]) for i in range(0,len(ids),8)]
    save_rows(tag,rows)
    return rows,sizes


def cls_score(rows,key):
    truth = np.asarray([r["class_labels"] for r in rows])
    decisions = np.asarray([r["cls"][key] for r in rows],dtype=bool)
    tp = np.sum(decisions & (truth==1), axis=0)
    fp = np.sum(decisions & (truth==-1), axis=0)
    fn = np.sum(~decisions & (truth==1), axis=0)
    f1 = 2*tp / np.maximum(1,2*tp+fp+fn)
    score = macro_f1(decisions,truth)
    assert abs(f1.mean()-score) < 1e-12
    small = np.asarray([r["small"] for r in rows],dtype=bool)
    plant = dict(tp=int(tp[PLANT]), fp=int(fp[PLANT]), fn=int(fn[PLANT]),
                 small_tp=int((small & decisions[:,PLANT]).sum()), small_n=int(small.sum()),f1=float(f1[PLANT]))
    return {"macro_f1":score,"class_f1":f1.tolist(),"plant":plant}


def det_score(rows,key):
    truths = [{"labels":r["gt_classes"],"boxes":np.asarray(r["gt_boxes"]).reshape(-1,4)} for r in rows]
    preds = [{"labels":r["box_classes"],"boxes":np.asarray(r["boxes"]).reshape(-1,4),"scores":r["det"][key]} for r in rows]
    score,aps = detection_map(preds,truths)
    return {"mAP50":score,"class_ap50":aps}


def seg_score(rows,key):
    mat = np.zeros(441,dtype=np.int64)
    for row in rows:
        indices,counts = row["seg"][key]
        mat[indices] += counts
    mat = mat.reshape(21,21)
    unions = mat.sum(0)+mat.sum(1)-mat.diagonal()
    ious = np.divide(mat.diagonal(),unions,out=np.zeros(21,dtype=float),where=unions>0)
    return {"mIoU":float(ious[unions>0].mean()),
            "class_iou":[float(x) if u else None for x,u in zip(ious,unions)]}


SCORERS = {"cls":(cls_score,"macro_f1"),"det":(det_score,"mAP50"),"seg":(seg_score,"mIoU")}


def scores(rows,recipe):
    out = {"n":len(rows)}
    for task,(scorer,_) in SCORERS.items():
        out.update(scorer(rows,recipe[task]))
    out["mean"] = (out["macro_f1"]+out["mAP50"]+out["mIoU"])/3
    return out


def main():
    OUT.mkdir(exist_ok=False)
    weights_sha,split_sha = sha(WEIGHTS),sha(SPLIT_FILE)
    assert weights_sha==WEIGHTS_SHA and split_sha==SPLIT_SHA
    split = json.loads(SPLIT_FILE.read_bytes())
    dev,hold = split["dev"],split["hold"]
    assert (len(dev),len(hold),len(set(dev+hold))) == (157,158,315)
    assert VOC_CLASSES[PLANT] == "pottedplant"
    assert all(choices[0]=="identity" and len(set(choices))==len(choices) for choices in rules.ALL.values())
    protocol = dict(started_utc=now(),checkpoint=str(WEIGHTS),checkpoint_sha256=weights_sha,split_sha256=split_sha,
        dev_ids=dev,hold_ids=hold,classes=list(VOC_CLASSES),grid=rules.ALL,
        precision="FP32",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),batch=8,
        sources={s:sha(HERE/s) for s in ("overall5.py","overall_rules.py")},
        selection="Independent component maxima on development; ties within 1e-12 prefer first listed, identity first. Plant decisions are frozen.",
        scoring="Unweighted mean of 20-class macro F1, VOC all-point mAP50 and 21-class mIoU with nonempty unions.")
    save("protocol.json",protocol)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    saved = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    assert saved["source_epoch"]==21 and saved["candidate"]=="c5_local_roi_gain12__budget"
    cfg = saved["args"]
    assert cfg["class_threshold"]==.5
    model = MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(saved["model"],strict=True)
    model = model.float().cuda().eval().requires_grad_(False)
    del saved
    _,official_order = split_ids(DATA,cfg["seed"],cfg["train_ratio"])
    assert set(official_order)==set(dev+hold) and len(official_order)==315
    found,search_batches = collect(model,cfg,dev,rules.ALL,"tuning")
    choices, selected = {},{}
    for task,(scorer,metric) in SCORERS.items():
        choices[task] = {k:scorer(found,k) for k in rules.ALL[task]}
        top = max(s[metric] for s in choices[task].values())
        selected[task] = next(k for k in rules.ALL[task] if choices[task][k][metric]>=top-1e-12)
    assert all((s["plant"]["small_tp"],s["plant"]["fp"])==(3,4) for s in choices["cls"].values())
    locked = dict(selected=selected,components=choices,sealed_utc=now(),protocol_sha256=sha(OUT/"protocol.json"))
    save("selection.json",locked)
    seal = sha(OUT/"selection.json")
    print("SEALED",selected,seal,flush=True)
    grid = {t:list(dict.fromkeys(("identity",k))) for t,k in selected.items()}
    again,dev_batches = collect(model,cfg,dev,grid,"dev")
    study_ref,study_best = scores(found,IDENTITY),scores(found,selected)
    dev_scores = {"incumbent":scores(again,IDENTITY),"selected":scores(again,selected)}
    assert dev_scores=={"incumbent":study_ref,"selected":study_best}
    for a,b in zip(found,again):
        assert a["id"]==b["id"]
        for t in grid:
            assert all(a[t][k]==b[t][k] for k in grid[t])
    del found
    assert sha(OUT/"selection.json")==seal
    held,hold_batches = collect(model,cfg,hold,grid,"hold")
    indexed = {r["id"]:r for r in again+held}
    joined = [indexed[i] for i in official_order]
    result = {"dev":dev_scores}
    for tag,rows in (("hold",held),("all",joined)):
        result[tag] = {"incumbent":scores(rows,IDENTITY),"selected":scores(rows,selected)}
    for tag in result:
        assert result[tag]["selected"]["plant"]==result[tag]["incumbent"]["plant"]
    prior = {"dev":(.8895514907701202,.8006004011390144,.8174683859136157),
             "hold":(.8866497997279957,.8022671150246541,.825954389935662)}
    for tag,expected in prior.items():
        actual = [result[tag]["incumbent"][m] for m in ("macro_f1","mAP50","mIoU")]
        assert np.allclose(actual,expected,rtol=0,atol=2e-6),(tag,actual,expected)
    outputs = {n:sha(OUT/n) for n in ("tuning.jsonl","dev.jsonl","hold.jsonl","protocol.json","selection.json")}
    summary = dict(finished_utc=now(),scores=result,selected=selected,selection_sha256=seal,
                   checkpoint_sha256=weights_sha,forward_batch_sizes={"tuning":search_batches,"dev":dev_batches,"hold":hold_batches},
                   official_order=official_order,artifacts=outputs)
    save("summary.json",summary)
    print("OVERALL5_DONE", [(k,result[k]["incumbent"]["mean"],result[k]["selected"]["mean"]) for k in result],flush=True)


if __name__=="__main__":
    main()
