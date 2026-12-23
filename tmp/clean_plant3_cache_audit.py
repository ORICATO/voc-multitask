"""Reproduce the three non-edit controls from the archived epoch-21 VOC predictions."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def audit(project):
    review = project / "第21轮 Cloud Studio 验证"
    path = project / "第一阶段_盆栽分类头权重编辑/实验结果/cache.npz"
    cache_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    assert cache_hash == "25b1786e231eedd1c951951199222c6e9b8f2e3635294f48593aef1a64b32989"
    a = np.load(path,allow_pickle=False)
    weights_hash = str(a["checkpoint_sha256"])
    assert weights_hash == "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
    mask = a["is_val"]
    names = a["names"].tolist()
    ids, small, y, logits = (a[k][mask] for k in ("ids","small","labels","logits"))
    val = [json.loads(s) for s in (review/"per_image.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["image_id"] for r in val] == ids.tolist()
    probs = np.array([[r["classification"]["probabilities"][name] for name in names] for r in val],dtype=np.float32)
    archive_labels = [[1 if n in r["classification"]["positive"] else
                       0 if n in r["classification"]["ignored"] else -1 for n in names] for r in val]
    np.testing.assert_array_equal(y,archive_labels)
    cache_probs = 1/(1+np.exp(-logits))
    for t in (0.1,0.2,0.3,0.4,0.5):
        np.testing.assert_array_equal(probs[:,15]>=t,cache_probs[:,15]>=t)
    np.testing.assert_array_equal(probs>=.5, cache_probs>=.5)
    groups = {}
    for i, iid in enumerate(ids.tolist()):
        group = (int(y[i,15]), bool(logits[i,15]>=0), bool(small[i]))
        groups.setdefault(group,[]).append(iid)
    quotas = {(-1,False,False):142,(-1,True,False):2,(1,True,False):6,(1,False,False):1,(1,False,True):6}
    rng = random.Random(42)
    selected = set()
    for key in sorted(groups):
        members = sorted(groups[key])
        rng.shuffle(members)
        selected.update(members[:quotas.get(key,0)])
    dev = np.array([i for i,iid in enumerate(ids) if iid in selected])
    hold = np.array([i for i,iid in enumerate(ids) if iid not in selected])
    assert (len(dev),len(hold)) == (157,158)
    det = np.array([max((b["score"] for b in r["detection"]["predictions"] if b["class"]=="pottedplant"),default=0) for r in val],dtype=np.float32)

    def score(sub,t,d):
        g = probs[sub] >= .5
        g[:,15] = probs[sub,15] >= t
        if d is not None:
            g[:,15] |= det[sub]>=d
        pos,neg = y[sub]==1, y[sub]==-1
        tp,fp,fn = (m.sum(0) for m in (pos & g,neg & g,pos & ~g))
        f1s = 2*tp / np.maximum(1,2*tp+fp+fn)
        sg = small[sub] & pos[:,15]
        old,new = probs[sub,15]>=.5,g[:,15]
        flips = {k:ids[sub][mask].tolist() for k,mask in (
            ("fixed_fn",pos[:,15]&~old&new),("new_fp",neg[:,15]&~old&new),
            ("lost_tp",pos[:,15]&old&~new),("fixed_fp",neg[:,15]&old&~new))}
        return dict(threshold=t,detection=d,tp=int(tp[15]),fp=int(fp[15]),fn=int(fn[15]),
                    tn=int((neg[:,15]&~new).sum()),f1=float(f1s[15]),macro_f1=float(f1s.mean()),
                    small_tp=int((sg&new).sum()),small_n=int(sg.sum()),ignored=int((y[sub,15]==0).sum()),
                    changes=flips)
    grids={"baseline":[(.5,None)],"threshold":[(t,None) for t in (.1,.2,.3,.4)],
           "fusion":[(.5,d) for d in (.35,.5,.7,.85)]}
    dev_table,chosen,hold_table={},{},{}
    for k,g in grids.items():
        dev_table[k]=[score(dev,t,d) for t,d in g]
        pick=max(dev_table[k],key=lambda s:(s["f1"],s["small_tp"]/s["small_n"],-len(s["changes"]["new_fp"]),
                                             -(1-s["detection"] if k=="fusion" else abs(.5-s["threshold"]))))
        chosen[k]=[pick["threshold"],pick["detection"]]
        hold_table[k]=score(hold,*chosen[k])
    sys.path.insert(0,str(project/"基线（不包括权重）"/"_train"))
    from metrics import confusion_matrix,detection_map
    def boxes(items):
        return dict(boxes=np.array([b["xyxy"] for b in items]).reshape(-1,4),
                    labels=np.array([names.index(b["class"])+1 for b in items]),
                    scores=np.array([b.get("score",0) for b in items]))
    pred,gt=[],[]
    matrix=np.zeros((21,21),dtype=np.int64)
    for i in hold:
        r=val[i]
        pred.append(boxes(r["detection"]["predictions"]))
        gt.append(boxes(r["detection"]["ground_truth"]))
        with Image.open(review/r["mask_prediction"]) as image, Image.open(project/"VOCdataset/trainval/trainval_segmentations"/(r["image_id"]+".png")) as label:
            matrix += confusion_matrix([np.asarray(image)],[np.asarray(label)])
    ap,_=detection_map(pred,gt)
    inter=matrix.diagonal();union=matrix.sum(0)+matrix.sum(1)-inter
    iou=float(np.mean(inter[union>0]/union[union>0]))
    for m in hold_table.values():
        m.update(mAP50=ap,mIoU=iou,mean=(ap+iou+m["macro_f1"])/3)
    return dict(note="Historical FP32 predictions only; no new model forward or edited checkpoints.",
                weights_sha256=weights_hash,cache_sha256=cache_hash,
                per_image_sha256=hashlib.sha256((review/"per_image.jsonl").read_bytes()).hexdigest(),
                max_archived_vs_cache_prob_error=float(np.abs(probs-cache_probs).max()),
                dev_ids=ids[dev].tolist(),hold_ids=ids[hold].tolist(),dev=dev_table,chosen=chosen,hold=hold_table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("project",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=audit(args.project)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(json.dumps(result["hold"],indent=1))
