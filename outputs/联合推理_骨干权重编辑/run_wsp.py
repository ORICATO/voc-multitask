"""Fit independent backbone edits and reproduce paired validation with frozen joint inference."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
PROJECT = Path(os.environ.get("VOC_PROJECT", Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))
SOURCE = Path(os.environ.get("VOC_BASE", WORK / "tmp/epoch21_cloud_review/best_epoch21_model.pth"))
DATA = PROJECT / "VOCdataset"
EXPECTED_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
RULE = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
RULE_PATH = PROJECT / "三任务综合优化_单次前向"
sys.path.extend(map(str, [PROJECT / "基线（不包括权重）/_train",
    WORK / "tmp/clean_plant3_local_replay/vendor", RULE_PATH]))
from data import VOCMultiTask, split_ids, MEAN, STD
from metrics import macro_f1, detection_map, confusion_matrix, box_iou
from overall_rules import apply_selected
from model import MultiTaskModel
from backbone import build_backbone
from voc_heads import MultiTaskHeads

COND = ("clean", "dark", "contrast", "blur", "noise")


def save_json(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def sha(p):
    with p.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def checked_weights(original, patch):
    updated, changes = dict(original), {}
    if not patch:
        raise ValueError("Empty backbone edit")
    for name, value in patch.items():
        if name not in original or not name.startswith("backbone.") or not original[name].is_floating_point():
            raise ValueError(f"Invalid edited parameter: {name}")
        before = original[name]
        delta = value.detach().to(before)
        if delta.shape != before.shape or not torch.isfinite(delta).all():
            raise ValueError(f"Invalid delta: {name}")
        after = before + delta
        if not torch.isfinite(after).all():
            raise ValueError(f"Nonfinite edited parameter: {name}")
        diff = after - before
        changes[name] = {"changed": int(torch.count_nonzero(diff)),
                         "relative_l2": float(diff.norm() / before.norm().clamp_min(1e-12))}
        updated[name] = after
    if not sum(x["changed"] for x in changes.values()):
        raise ValueError("No physical parameter changed")
    return updated, changes


def checked_model(state):
    model = MultiTaskModel(build_backbone(None, pretrained=False), MultiTaskHeads())
    model.load_state_dict(state, strict=True)
    return model.cuda().float().eval().requires_grad_(False)


def fit(group, baseline, model, cfg, train):
    if group == "spatial":
        from spatial_edits import build_spatial as build
    elif group == "semantic":
        from semantic_edits import build_semantic as build
    else:
        from robust_edits import build_robust as build
    # Deterministic original training order. A deliberately unaugmented dataset is used for calibration.
    ds = VOCMultiTask(DATA, train, False, canvas=cfg["canvas"], with_original=True)
    patches = build(model, ds, train)
    changed_during_fit = [k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), baseline["model"][k])]
    if changed_during_fit:
        raise ValueError(f"Calibration altered the source model: {changed_during_fit}")
    save_json(HERE / "校准" / f"{group}.json", build.stats)
    folder = HERE / "权重"
    folder.mkdir(exist_ok=True)
    for name, delta in patches.items():
        updated, changes = checked_weights(baseline["model"], delta)
        path = folder / f"{name}.pth"
        temp = path.with_suffix(".partial")
        torch.save({"model": updated, "args": cfg, "epoch": baseline["epoch"],
                    "backbone_edit": name, "source_sha256": EXPECTED_SHA, "joint_recipe": RULE}, temp)
        temp.replace(path)
        loaded = load_checkpoint(path)
        for key, before in baseline["model"].items():
            assert torch.equal(loaded["model"][key], updated[key])
            assert torch.equal(before, loaded["model"][key]) or key in changes
        assert all(k.startswith("backbone.") for k in changes)
        save_json(folder / f"{name}.json", {"checkpoint": path.name, "sha256": sha(path),
                  "base_sha256": EXPECTED_SHA, "changes": changes, "all_other_tensors_identical": True})
        print("saved", name, changes, flush=True)


def matched(pred, truth, score_min):
    used = set()
    overlaps = box_iou(pred["boxes"], truth["boxes"])
    for i in np.argsort(-pred["scores"], kind="stable"):
        if pred["scores"][i] < score_min:
            break
        possibles = np.flatnonzero(truth["labels"] == pred["labels"][i])
        if len(possibles):
            j = int(possibles[np.argmax(overlaps[i, possibles])])
            if overlaps[i, j] >= .5 and j not in used:
                used.add(j)
    return used


def transform(sample, condition):
    if condition == "clean":
        return sample["image"]
    image_id = sample["image_id"]
    with Image.open(DATA / "trainval/trainval_images" / f"{image_id}.jpg") as original:
        im = original.convert("RGB")
    if condition == "blur":
        im = im.filter(ImageFilter.GaussianBlur(radius=2))
    else:
        x = np.asarray(im, dtype=np.float32) / 255
        if condition == "dark":
            x = x * .5
        elif condition == "contrast":
            x = .5 + .25 * (x - .5)
        elif condition == "noise":
            seed = int.from_bytes(hashlib.sha256(("wsp42/" + image_id).encode()).digest()[:8], "little")
            x = x + np.random.default_rng(seed).standard_normal(x.shape, dtype=np.float32) * .12
        else:
            raise ValueError(condition)
        im = Image.fromarray(np.rint(255 * np.clip(x, 0, 1)).astype("uint8"))
    geo = sample["geometry"]
    h, w = geo.resized_size
    left, top = geo.pad_xy
    canvas = np.zeros((*geo.canvas_size, 3), np.float32)
    canvas[top:top+h,left:left+w] = np.asarray(im.resize((w,h), Image.Resampling.BILINEAR), np.float32) / 255
    return torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1)).contiguous()


def row_record(s, obj):
    y = s["class_labels"].numpy()
    pred = {k:obj[k].cpu().numpy() for k in ("boxes","scores","labels")}
    truth = {k:s["original_"+k].numpy() for k in ("boxes","labels")}
    g = s["original_mask"].numpy()
    mask = obj["mask"].cpu().numpy()
    cm = confusion_matrix([mask], [g])
    boxes = truth["boxes"]
    areas = np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    lo = np.maximum(boxes[:,None,:2],boxes[None,:,:2])
    hi = np.minimum(boxes[:,None,2:],boxes[None,:,2:])
    cover = np.prod(np.maximum(0,hi-lo),axis=-1) / np.maximum(1,areas[:,None])
    np.fill_diagonal(cover,0)
    crowded = np.flatnonzero(cover.max(axis=1)>=.5) if len(boxes) else []
    small_labels = []
    for c in np.flatnonzero(y==1):
        sizes = areas[truth["labels"]==c+1]
        if len(sizes) and sizes.max()/g.size < .05:
            small_labels.append(int(c))
    j = obj["class_present"].cpu().numpy()
    hits = matched(pred,truth,.50)
    tiny = np.flatnonzero(areas/g.size<.01)
    return {"id":s["image_id"],"y":y.tolist(),"cls":j.tolist(),
            "gt":{k:v.tolist() for k,v in truth.items()},
            "pred":{k:v.tolist() for k,v in pred.items()},
            "cm":[cm.ravel().nonzero()[0].tolist(),cm.ravel()[cm.ravel()!=0].tolist()],
            "small_cls":[sum(bool(j[c]) for c in small_labels),len(small_labels)],
            "crowd_detect":[sum(int(t) in hits for t in crowded),len(crowded)],
            "tiny_detect":[sum(int(t) in hits for t in tiny),len(tiny)]}


def summarize(rows):
    cm=np.zeros(441,"int64")
    tiny_iou=[]
    for row in rows:
        idx,ns=row["cm"]
        cm[idx]+=ns
        one=np.zeros(441,"int64"); one[idx]=ns; one=one.reshape(21,21)
        gt=one.sum(1)
        for c in range(1,21):
            if 0 < gt[c] < .01*one.sum():
                tiny_iou.append(one[c,c]/(gt[c]+one[:,c].sum()-one[c,c]))
    cm=cm.reshape(21,21)
    y=np.array([r["y"] for r in rows])
    cls=np.array([r["cls"] for r in rows])
    f=macro_f1(cls,y)*100
    gt=[{k:np.asarray(v) for k,v in r["gt"].items()} for r in rows]
    pred=[{k:np.asarray(v) for k,v in r["pred"].items()} for r in rows]
    ap=detection_map(pred,gt)[0]*100
    iou=100*cm.diagonal()/(cm.sum(1)+cm.sum(0)-cm.diagonal())
    targets={k:np.sum([r[k] for r in rows],axis=0).tolist() for k in ("small_cls","crowd_detect","tiny_detect")}
    weak_ids=[4,8,10,15]  # bottle, chair, diningtable, pottedplant
    tp=(cls&(y==1)).sum(0);fp=(cls&(y==-1)).sum(0);fn=(~cls&(y==1)).sum(0)
    targets.update(small_seg_mean_iou_pct=100*np.mean(tiny_iou),small_seg_n=len(tiny_iou),
                   chair_as_sofa=int(cm[9,18]),sofa_as_chair=int(cm[18,9]),
                   weak_cls_macro_f1=float(np.mean(200*tp[weak_ids]/(2*tp+fp+fn)[weak_ids])),
                   classification_fp=int(fp.sum()),classification_fn=int(fn.sum()),
                   foreground_as_background=int(cm[1:,0].sum()))
    return dict(n=len(rows),macro_f1=f,map50=ap,miou=iou.mean(),mean=(f+ap+iou.mean())/3,targets=targets)


def score(name, model, cfg, ids, condition):
    folder=HERE/"评估";folder.mkdir(exist_ok=True)
    ds=VOCMultiTask(DATA,ids,False,canvas=cfg["canvas"],with_original=True)
    rows=[]
    for start in range(0,len(ids),6):
        ss=[ds[i] for i in range(start,min(start+6,len(ids)))]
        geo=[s["geometry"] for s in ss]
        x=torch.stack([transform(s,condition) for s in ss]).cuda()
        outs=model(x,geo)
        raw=model.heads.predict(outs,geo,class_threshold=cfg["class_threshold"],
              score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for i,(item,s) in enumerate(zip(raw,ss)):
            obj=apply_selected(item,outs["segmentation"][i],geo[i],RULE)
            rows.append(row_record(s,obj))
    assert [r["id"] for r in rows]==ids
    rec=summarize(rows)
    datafile=folder/f"{name}_{condition}.jsonl.gz"
    with gzip.open(datafile.with_suffix(".partial"),"wt",encoding="utf8",compresslevel=3) as out:
        for r in rows:
            out.write(json.dumps(r,separators=(",",":"))+"\n")
    datafile.with_suffix(".partial").replace(datafile)
    rec.update(checkpoint=name,condition=condition,evidence_sha256=sha(datafile))
    save_json(folder/f"{name}_{condition}.json",rec)
    print("evaluated",name,condition,round(rec["mean"],5),flush=True)


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["fit","score"])
    cli.add_argument("names",nargs="+")
    cli.add_argument("--conditions",nargs="+",choices=COND,default=["clean"])
    args=cli.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    assert sha(SOURCE)==EXPECTED_SHA
    assert sha(RULE_PATH/"overall_rules.py")=="3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
    base=load_checkpoint(SOURCE);cfg=base["args"]
    train,val=split_ids(DATA,cfg["seed"],cfg["train_ratio"])
    assert len(train)==1258 and len(val)==315 and set(train).isdisjoint(val)
    assert val==(next(PROJECT.glob("*Cloud Studio*"))/"val_ids.txt").read_text().split()
    model=checked_model(base["model"])
    for name in args.names:
        if args.action=="fit":
            if name not in ("spatial","semantic","robust"):
                raise ValueError(name)
            fit(name,base,model,cfg,train)
        else:
            path=SOURCE if name=="baseline" else HERE/"权重"/f"{name}.pth"
            if name!="baseline":
                assert sha(path)==json.loads(path.with_suffix(".json").read_bytes())["sha256"]
            model.load_state_dict(base["model"] if name=="baseline" else load_checkpoint(path)["model"],strict=True)
            for condition in args.conditions:
                score(name,model,cfg,val,condition)


if __name__=="__main__":
    main()
