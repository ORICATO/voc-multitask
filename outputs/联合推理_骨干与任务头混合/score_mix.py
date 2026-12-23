"""Score all combinations of native/edited heads on one frozen backbone and image split."""
from contextlib import nullcontext
from copy import copy
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("WSP_BASE_CODE", str(HERE.parent/"联合推理_骨干权重编辑")))
import run_wsp as w
import overall_rules as rules

COMBINATIONS = {"none":(0,0,0), "cls":(1,0,0), "det":(0,1,0), "seg":(0,0,1),
                "cls_det":(1,1,0), "cls_seg":(1,0,1), "det_seg":(0,1,1), "all_heads":(1,1,1)}
_RULE = {"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}


def _head_outputs(heads,features,geo,cfg,selected):
    """Each requested component uses exactly its MultiTaskHeads.forward/predict operation."""
    cls,det,seg={},{},{}
    for i,head in enumerate(heads):
        if any(c==i for c,d,s in selected):
            logits=head.classification(features[-1],geo)
            cls[i]=head.classification.predict(logits,cfg["class_threshold"])[0]
        if any(d==i for c,d,s in selected):
            raw=head.detection(features)
            det[i]=head.detection.predict(raw,geo,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        if any(s==i for c,d,s in selected):
            logits=head.segmentation(features)
            seg[i]=logits,head.segmentation.predict(logits,geo)
    return cls,det,seg


def _fuse(index,geo,components,names):
    cls,det,seg=components
    results={}
    # Only cached_property values independent of the other varying heads are shared.
    # Keeping these caches per image bounds original-resolution float maps on a 16GB T4.
    restored,boost,detmax,support,reranked={},{},{},{},{}
    for n in names:
        c,d,s=COMBINATIONS[n]
        box=det[d][index]
        item=dict(**box,class_probabilities=cls[c][index],mask=seg[s][1][index])
        ctx=rules.prepare(item,seg[s][0][index],geo)
        for cache,key,attr in [(restored,s,"restored"),(boost,d,"box_boost"),
                               (detmax,d,"det_max"),(support,(d,s),"support")]:
            if key not in cache:
                cache[key]=getattr(ctx,attr)
            else:
                setattr(ctx,attr,cache[key])
        if (d,s) not in reranked:
            reranked[d,s]=rules.apply_det(ctx,_RULE["det"])
        results[n]={**item,"class_present":rules.apply_cls(ctx,_RULE["cls"]),
                    "scores":reranked[d,s],"mask":rules.apply_seg(ctx,_RULE["seg"])}
    return results


def _compact(sample,results):
    gt={k:sample["original_"+k].numpy() for k in ("labels","boxes")}
    boxes=gt["boxes"]
    areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    mask=sample["original_mask"].numpy()
    size=mask.size
    tiny=np.flatnonzero(areas/size<.01)
    if len(boxes):
        lo=np.maximum(boxes[:,None,:2],boxes[None,:,:2])
        hi=np.minimum(boxes[:,None,2:],boxes[None,:,2:])
        cover=np.maximum(hi-lo,0).prod(axis=-1)/np.maximum(1,areas[:,None])
        np.fill_diagonal(cover,0)
        crowded=np.flatnonzero(cover.max(1)>=.5)
    else:
        crowded=[]
    y=sample["class_labels"].numpy()
    small_labels=[c for c in np.flatnonzero(y==1) if np.any(gt["labels"]==c+1) and
                  areas[gt["labels"]==c+1].max()/size<.05]
    record={"id":sample["image_id"],"y":y.tolist(),"gt":{k:v.tolist() for k,v in gt.items()},
            "boxes":{},"detection":{},"variants":{}}
    names=list(results)
    masks=torch.stack([results[n]["mask"] for n in names]).cpu().numpy()
    present=torch.stack([results[n]["class_present"] for n in names]).cpu().numpy()
    keep=mask!=255
    source_pixels=21*mask[keep].astype(np.int64)
    for i,n in enumerate(names):
        _,d,s=COMBINATIONS[n]
        dkey=str(d)
        skey=f"{d}{s}"
        obj=results[n]
        if dkey not in record["boxes"]:
            record["boxes"][dkey]={k:obj[k].cpu().tolist() for k in ("labels","boxes")}
        if skey not in record["detection"]:
            pred={k:obj[k].cpu().numpy() for k in ("labels","boxes","scores")}
            hits=w.matched(pred,gt,.5)
            record["detection"][skey]=dict(scores=pred["scores"].tolist(),
                  tiny_detect=[sum(int(t) in hits for t in tiny),len(tiny)],
                  crowd_detect=[sum(int(t) in hits for t in crowded),len(crowded)])
        cm=np.bincount(source_pixels+masks[i][keep],minlength=441)
        ix=np.flatnonzero(cm)
        record["variants"][n]=dict(cls=present[i].tolist(),cm=[ix.tolist(),cm[ix].tolist()],
                             small_cls=[sum(bool(present[i,c]) for c in small_labels),len(small_labels)])
    return record


def unpack_row(record,combo):
    """Reconstruct the exact JSON schema accepted by run_wsp.summarize."""
    _,d,s=COMBINATIONS[combo]
    info=record["detection"][f"{d}{s}"]
    return {**{k:record[k] for k in ("id","y","gt")}, **record["variants"][combo],
            "pred":{**record["boxes"][str(d)], "scores":info["scores"]},
            "tiny_detect":info["tiny_detect"],"crowd_detect":info["crowd_detect"]}


def iter_rows(ledger,combo):
    with gzip.open(ledger,"rt",encoding="utf8") as stream:
        for line in stream:
            yield unpack_row(json.loads(line),combo)


def _reference(model,edited,images,geo,cfg,combo):
    # Copy the wrapper's module registry so that ordinary forward/predict sees the
    # selected submodules without allocating a second backbone or modifying the model.
    head=copy(model.heads)
    head._modules=model.heads._modules.copy()
    for flag,attr in zip(COMBINATIONS[combo],("classification","detection","segmentation")):
        if flag:
            setattr(head,attr,getattr(edited,attr))
    outputs=head(model.backbone(images),geo)
    native=head.predict(outputs,geo,class_threshold=cfg["class_threshold"],
                        score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
    return [rules.apply_selected(item,outputs["segmentation"][i],geo[i],_RULE)
            for i,item in enumerate(native)]


@torch.inference_mode()
def score_group(model,edited_heads,dataset,cfg,*,condition="clean",batch_size=6,
                ledger=None,qa_images=0,combinations=None):
    """Return combo -> run_wsp metrics. The compressed optional ledger is committed atomically.

    model contains the chosen backbone and native heads; edited_heads is a MultiTaskHeads
    on the same device. With combinations=['none'], edited_heads may be None.
    QA runs the ordinary unshared inference path on full batches and checks the requested
    leading images at tensor and per-image evidence level.
    """
    names=list(COMBINATIONS if combinations is None else combinations)
    if not names or len(set(names))!=len(names) or not set(names)<=COMBINATIONS.keys():
        raise ValueError(f"Invalid head combinations: {names}")
    if batch_size<1 or qa_images<0 or not len(dataset):
        raise ValueError("Expected a nonempty dataset, positive batch size and nonnegative QA count")
    if model.training or (edited_heads is not None and edited_heads.training):
        raise ValueError("Evaluation requires eval mode")
    if edited_heads is None and any(n!="none" for n in names):
        raise ValueError("Edited heads required for requested combinations")
    if w.RULE!=_RULE:
        raise ValueError("Unexpected joint rules")
    path=Path(ledger) if ledger is not None else None
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial") if path else None
    records=[]
    device=next(model.parameters()).device
    selected=[COMBINATIONS[n] for n in names]
    with gzip.open(temp,"wt",encoding="utf8",compresslevel=3) if temp else nullcontext(None) as stream:
        for start in range(0,len(dataset),batch_size):
            samples=[dataset[j] for j in range(start,min(start+batch_size,len(dataset)))]
            geo=[s["geometry"] for s in samples]
            images=torch.stack([w.transform(s,condition) for s in samples]).to(device)
            components=_head_outputs((model.heads,edited_heads),model.backbone(images),geo,cfg,selected)
            checks=min(len(samples),max(0,qa_images-start))
            reference={n:_reference(model,edited_heads,images,geo,cfg,n)[:checks] for n in names} if checks else {}
            for i,sample in enumerate(samples):
                results=_fuse(i,geo[i],components,names)
                record=_compact(sample,results)
                if i<checks:
                    for n in names:
                        ref=reference[n][i]
                        mismatch=[k for k in ref if not torch.equal(results[n][k],ref[k])]
                        if mismatch or unpack_row(record,n)!=w.row_record(sample,ref):
                            raise AssertionError(f"Ordinary inference mismatch {sample['image_id']}/{n}: {mismatch}")
                records.append(record)
                if stream:
                    stream.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
                del results
            del components,reference
    if hasattr(dataset,"ids") and [r["id"] for r in records]!=list(dataset.ids):
        raise ValueError("Evaluated image IDs differ from dataset order")
    result={n:w.summarize([unpack_row(r,n) for r in records]) for n in names}
    if path:
        temp.replace(path)
    return result
