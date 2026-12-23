"""Score the two versions of each course head on one shared backbone and both inference modes."""
from contextlib import contextmanager
from copy import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.append(os.environ.get("VOC_SCORE_MIX_CODE",str(HERE.parent/"联合推理_骨干与任务头混合")))
sys.path.append(os.environ.get("VOC_PILOT",str(HERE.parent/"检测教师蒸馏")))
import score_mix as mix
from evidence import match_instances

w=mix.w
COMBINATIONS=mix.COMBINATIONS
MODES=("native","joint")
HEADS=("classification","detection","segmentation")
RULE_SHA="3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
SPLITS={"c273580005a4bffa3da56da89406546878da514cfeae8452a311d83315940957":200,
        "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650":315}


def _check(valid,message):
    if not valid:
        raise ValueError(message)


def _select(request,available):
    selected=list(available) if request is None else ([request] if isinstance(request,str) else list(request))
    _check(selected and len(selected)==len(set(selected)) and set(selected)<=set(available),
           f"Unknown, empty or repeated selection {selected}")
    return [n for n in available if n in selected]


def _config(dataset,cfg):
    ids=list(dataset.ids)
    digest=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
    _check(SPLITS.get(digest)==len(ids)==len(dataset) and not dataset.train and dataset.with_original
           and dataset.canvas==512,"Expected the archived ordered dev200 or val315 split at 512")
    _check([cfg[k] for k in ("class_threshold","score_threshold","nms_iou")]==[.5,.05,.6],
           "Wrong native inference thresholds")
    _check(w.RULE==mix._RULE and w.sha(Path(mix.rules.__file__))==RULE_SHA,"Wrong course inference rules")
    return ids


@contextmanager
def _eval_mode(*models):
    states={m:m.training for root in models if root is not None for m in root.modules()}
    for root in models:
        if root is not None:
            _check(all(p.dtype==torch.float32 for p in root.parameters()),"Expected FP32 model")
            root.eval()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        yield
    finally:
        for module,flag in states.items():
            module.training=flag


def _batches(dataset,ids,device):
    for start in range(0,len(ids),6):
        samples=[dataset[j] for j in range(start,min(start+6,len(ids)))]
        geo=[s["geometry"] for s in samples]
        _check([s["image_id"] for s in samples]==ids[start:start+len(samples)] and all(not g.flipped for g in geo),
               "Unexpected image order or flipped validation input")
        images=torch.stack([s["image"] for s in samples]).to(device=device,dtype=torch.float32)
        yield samples,geo,images


def _groups(boxes,size):
    boxes=np.asarray(boxes,np.float32).reshape(-1,4)
    area=(boxes[:,2:]-boxes[:,:2]).prod(1)
    frac=area/np.float32(size[0]*size[1])
    inter=np.maximum(0,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(2)
    cover=inter/np.maximum(1,area[:,None])
    np.fill_diagonal(cover,0)
    return dict(all=np.ones(len(boxes),bool),tiny=frac<.01,small_01_to_05=(frac>=.01)&(frac<.05),
                under5=frac<.05,crowded=np.any(cover>=.5,axis=1))


def _keys(name,mode):
    c,d,s=COMBINATIONS[name]
    return (f"n{c}",f"n{d}",f"n{s}") if mode=="native" else ("j"+name,f"j{d}{s}","j"+name)


def _image_record(sample,geo,components,index,names,modes,qa):
    cls,det,seg=components
    labels=sample["original_labels"].cpu().numpy()
    boxes=sample["original_boxes"].cpu().numpy()
    y=sample["class_labels"].cpu().numpy()
    mask=sample["original_mask"].cpu().numpy()
    size=list(sample["original_size"])
    gt=dict(boxes=boxes.tolist(),labels=labels.tolist())
    groups=_groups(boxes,size)
    small_classes=[c for c in np.flatnonzero(y==1) if np.any(labels==c+1) and groups["under5"][labels==c+1].all()]
    keep=mask!=255
    gt_pixels=21*mask[keep].astype(np.int64)
    record=dict(id=sample["image_id"],size=size,y=y.tolist(),gt=gt,combos=names,modes=modes,
                boxes={},classification={},detection={},segmentation={})
    joint=mix._fuse(index,geo,components,names) if "joint" in modes else {}
    proof={}
    for name in names:
        c,d,s=COMBINATIONS[name]
        if str(d) not in record["boxes"]:
            record["boxes"][str(d)]={k:det[d][index][k].cpu().tolist() for k in ("boxes","labels")}
        for mode in modes:
            ck,dk,sk=_keys(name,mode)
            if mode=="native":
                p=cls[c][index]
                item={**det[d][index],"class_probabilities":p,"class_present":p>=.5,"mask":seg[s][1][index]}
            else:
                item=joint[name]
            if ck not in record["classification"]:
                present=item["class_present"].cpu().numpy()
                record["classification"][ck]=dict(cls=present.tolist(),small_cls=[int(present[small_classes].sum()),len(small_classes)])
            if sk not in record["segmentation"]:
                predicted=item["mask"].cpu().numpy()
                cm=np.bincount(gt_pixels+predicted[keep],minlength=441)
                nz=np.flatnonzero(cm)
                record["segmentation"][sk]=[nz.tolist(),cm[nz].tolist()]
            if dk not in record["detection"]:
                scores=item["scores"].cpu().tolist()
                pred={**record["boxes"][str(d)],"scores":scores}
                matched=match_instances(pred,gt)
                indices=np.asarray(list(matched),dtype=np.int64)
                counts={g:[int(flags[indices].sum()),int(flags.sum())] for g,flags in groups.items()}
                record["detection"][dk]=dict(scores=scores,hits={str(j):k for j,k in matched.items()},recall=counts,
                                             FP=sum(v>=.5 for v in scores)-len(indices))
            if qa:
                proof[name,mode]={k:v.detach().cpu() for k,v in item.items()}
    return record,proof


def unpack_row(record,combo,mode):
    _check(combo in record["combos"] and mode in record["modes"],"Requested cell is absent from ledger")
    ck,dk,sk=_keys(combo,mode)
    _,d,_=COMBINATIONS[combo]
    det=record["detection"][dk]
    return {**{k:record[k] for k in ("id","y","gt")},**record["classification"][ck],"cm":record["segmentation"][sk],
            "pred":{**record["boxes"][str(d)],"scores":det["scores"]},
            "tiny_detect":det["recall"]["tiny"],"crowd_detect":det["recall"]["crowded"]}


def iter_rows(ledger,combo,mode):
    with gzip.open(ledger,"rt",encoding="utf-8") as f:
        for line in f:
            yield unpack_row(json.loads(line),combo,mode)


def _summary(records):
    result={}
    for name in records[0]["combos"]:
        result[name]={}
        for mode in records[0]["modes"]:
            metrics=w.summarize([unpack_row(r,name,mode) for r in records])
            _,d,_=_keys(name,mode)
            infos=[r["detection"][d] for r in records]
            rec={}
            for group in infos[0]["recall"]:
                hits,total=np.sum([i["recall"][group] for i in infos],axis=0).tolist()
                rec[group]=dict(hits=hits,total=total,recall_pct=100*hits/total if total else None)
            tp=rec["all"]["hits"]
            metrics.update(TP=tp,FP=sum(i["FP"] for i in infos),FN=rec["all"]["total"]-tp,recall=rec)
            result[name][mode]=metrics
    # Check finiteness and make all numbers safe for JSON or torch weights_only checkpoint histories.
    return json.loads(json.dumps(result,allow_nan=False))


def replay(ledger):
    with gzip.open(ledger,"rt",encoding="utf-8") as f:
        records=list(map(json.loads,f))
    _check(bool(records),"Empty ledger")
    ids=[r["id"] for r in records]
    digest=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
    _check(SPLITS.get(digest)==len(ids) and all((r["combos"],r["modes"])==(records[0]["combos"],records[0]["modes"])
                                                for r in records),"Incomplete or inconsistent matrix ledger")
    return _summary(records)


def _qa_batch(model,edited,samples,geo,images,cfg,names,modes,batch_records,proofs):
    # Independently run ordinary MultiTaskHeads.forward/predict for each selected combination.
    for name in names:
        heads=copy(model.heads)
        heads._modules=model.heads._modules.copy()
        for flag,attr in zip(COMBINATIONS[name],HEADS,strict=True):
            if flag:
                setattr(heads,attr,getattr(edited,attr))
        outputs=heads(model.backbone(images),geo)
        raw=heads.predict(outputs,geo,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],
                          nms_iou=cfg["nms_iou"])
        for i,p in enumerate(raw):
            for mode in modes:
                ref=p if mode=="native" else mix.rules.apply_selected(p,outputs["segmentation"][i],geo[i],w.RULE)
                got=proofs[i][name,mode]
                _check(got.keys()==ref.keys() and all(torch.equal(got[k],v.cpu()) for k,v in ref.items())
                       and unpack_row(batch_records[i],name,mode)==w.row_record(samples[i],ref),
                       f"Independent QA mismatch for {samples[i]['image_id']}/{name}/{mode}")


def _write(path,records):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        with tmp.open("wb") as stream,gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0,compresslevel=3) as gz:
            for r in records:
                gz.write((json.dumps(r,separators=(",",":"),allow_nan=False)+"\n").encode())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.inference_mode()
def score(model,edited_heads,dataset,cfg,*,ledger=None,qa=False,combos=None,modes=("native","joint")):
    ids=_config(dataset,cfg)
    names=_select(combos,COMBINATIONS)
    modes=_select(modes,MODES)
    _check(edited_heads is not None or names==["none"],"Selected combination requires edited task heads")
    device=next(model.parameters()).device
    selected=[COMBINATIONS[n] for n in names]
    records=[]
    with _eval_mode(model,edited_heads),torch.autocast(device_type=device.type,enabled=False):
        for batch_no,(samples,geo,images) in enumerate(_batches(dataset,ids,device)):
            components=mix._head_outputs((model.heads,edited_heads),model.backbone(images),geo,cfg,selected)
            checks=qa and batch_no==0
            batch_records,proofs=[],[]
            for i,sample in enumerate(samples):
                row,proof=_image_record(sample,geo[i],components,i,names,modes,checks)
                batch_records.append(row)
                proofs.append(proof)
            del components
            if checks:
                _qa_batch(model,edited_heads,samples,geo,images,cfg,names,modes,batch_records,proofs)
            records.extend(batch_records)
    result=_summary(records)
    if ledger is not None:
        _write(ledger,records)
    return result


@torch.inference_mode()
def native_head_metrics(model,dataset,cfg,active):
    """Return only the requested epoch-selection scores. Each active head runs once per image."""
    ids=_config(dataset,cfg)
    names=_select(active,HEADS)
    device=next(model.parameters()).device
    probs,ys,preds,gts=[],[],[],[]
    cm=np.zeros((21,21),dtype=np.int64)
    with _eval_mode(model),torch.autocast(device_type=device.type,enabled=False):
        for samples,geo,images in _batches(dataset,ids,device):
            features=model.backbone(images)
            if "classification" in names:
                cl=model.heads.classification
                p,_=cl.predict(cl(features[-1],geo),cfg["class_threshold"])
                probs.extend(p.cpu().numpy())
                ys.extend(s["class_labels"].cpu().numpy() for s in samples)
            if "detection" in names:
                det=model.heads.detection
                pred=det.predict(det(features),geo,score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
                preds.extend({k:b[k].cpu().numpy() for k in ("boxes","labels","scores")} for b in pred)
                gts.extend({k:s["original_"+k].cpu().numpy() for k in ("boxes","labels")} for s in samples)
            if "segmentation" in names:
                seg=model.heads.segmentation
                masks=seg.predict(seg(features),geo)
                cm+=w.confusion_matrix([m.cpu().numpy() for m in masks],[s["original_mask"].cpu().numpy() for s in samples])
    result={}
    if "classification" in names:
        result["classification"]=100*float(w.macro_f1(probs,ys,threshold=cfg["class_threshold"]))
    if "detection" in names:
        result["detection"]=100*float(w.detection_map(preds,gts)[0])
    if "segmentation" in names:
        union=cm.sum(0)+cm.sum(1)-cm.diagonal()
        _check(np.all(union>0),"Empty class in fixed split mIoU")
        result["segmentation"]=float((100*cm.diagonal()/union).mean())
    return result
