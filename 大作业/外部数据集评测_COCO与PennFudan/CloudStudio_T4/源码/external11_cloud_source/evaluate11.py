"""Frozen four-way VOC-20 evaluation on an external COCO split; one shared backbone pass."""
import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
COURSE = Path(os.environ.get("EXT11_COURSE", PROJECT / "基线（不包括权重）/_train"))
SOURCE = Path(os.environ.get("EXT11_PROTOCOL", PROJECT / "课程原图方法消融实验/含检测尺度的扩展消融/output/protocol.json"))
BASE = Path(os.environ.get("EXT11_BASE", HERE.parent / "epoch21_cloud_review/best_epoch21_model.pth"))
VENDOR = Path(os.environ.get("EXT11_VENDOR", HERE.parent / "clean_plant3_local_replay/vendor"))
RULES = Path(os.environ.get("EXT11_RULES", HERE.parent / "overall5"))
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
sys.path.extend(map(str, (COURSE, VENDOR, RULES)))
from backbone import build_backbone
from model import MultiTaskModel
from voc_heads import MultiTaskHeads, VOC_CLASSES
from metrics import box_iou, voc_ap, confusion_matrix
import overall_rules as rules

STATES = ("original","edited")
MODES = ("native","joint")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def load_models():
    proto=json.loads(SOURCE.read_bytes())
    assert sha(BASE)==proto["base_sha256"]==BASE_SHA
    assert sha(rules.__file__)==proto["source_sha256"]["overall_rules.py"]
    import inspect
    kwargs={"weights_only":True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    ckpt=torch.load(BASE,map_location="cpu",**kwargs)
    assert ckpt["epoch"]==20
    cfg=ckpt["args"]
    assert cfg["canvas"]==512 and all(cfg[k]==v for k,v in proto["settings"].items())
    assert proto["recipes"]["joint"]=={"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(ckpt["model"],strict=True)
    edited=copy.deepcopy(model.heads)
    edited.segmentation.classifier.bias[0].sub_(1.)
    assert edited.detection.scales.tolist()==proto["original_scales"]
    edited.detection.scales.add_(torch.tensor(proto["scale_delta"]))
    assert edited.detection.scales.tolist()==proto["edited_scales"]
    before=model.heads.state_dict()
    changes={k:int((v!=before[k]).sum()) for k,v in edited.state_dict().items() if not torch.equal(v,before[k])}
    assert changes=={"segmentation.classifier.bias":1,"detection.scales":5}
    model.cuda().float().eval().requires_grad_(False)
    edited.cuda().float().eval().requires_grad_(False)
    return model,edited,cfg,dict(baseline_sha256=BASE_SHA, historical_protocol_sha256=sha(SOURCE),
        inference_rule_sha256=sha(rules.__file__),class_names=list(VOC_CLASSES),settings=proto["settings"],
        original_scales=proto["original_scales"],edited_scales=proto["edited_scales"],changed_elements=changes,
        recipe=proto["recipes"]["joint"],torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),precision="FP32")


def values(t):
    return t.cpu().tolist()


def cm_sparse(pred,truth):
    matrix=confusion_matrix([pred.cpu().numpy()],[truth]).flatten()
    indices=np.flatnonzero(matrix)
    return [indices.tolist(),matrix[indices].tolist()]


def evidence(rows, state, items, outputs, samples, geos, recipe):
    assert len(rows)==len(items)==len(samples)==len(geos)
    for i,(r,item,s,geo) in enumerate(zip(rows,items,samples,geos)):
        pi=outputs["segmentation"][i]
        revised=rules.apply_selected(item,pi,geo,recipe)
        cm=s["original_mask"].numpy()
        r[state]={"box":values(item["boxes"]),"box_class":values(item["labels"])}
        for key,pred in (("native",item),("joint",revised)):
            r[state][key]=dict(cls=values(pred["class_present"]),scores=values(pred["scores"]),cm=cm_sparse(pred["mask"],cm))


def keep_list(batch):
    return batch


@torch.inference_mode()
def infer(args):
    from coco_voc11 import COCOVoc20,POLICY
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    model,edited,cfg,protocol=load_models()
    allow=None if args.ids is None else list(map(int,args.ids.read_text(encoding="utf-8-sig").split()))
    dataset=COCOVoc20(args.images,args.annotations,ids=allow,canvas=cfg["canvas"])
    assert dataset.voc_names==tuple(VOC_CLASSES) or list(dataset.voc_names)==list(VOC_CLASSES)
    ids=list(dataset.ids)
    assert ids==sorted(set(ids))
    protocol.update(ids=ids,annotations_sha256=sha(args.annotations),policy=POLICY,batch=args.batch,
                    adapter_sha256=sha(HERE/"coco_voc11.py"),evaluator_sha256=sha(__file__))
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=args.out/"protocol.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes())==protocol, "Existing session uses a different evaluation protocol"
    else:
        save(manifest,protocol)
    total=len(ids)
    chunks=args.out/"batches"
    chunks.mkdir(exist_ok=True)
    loader=torch.utils.data.DataLoader(dataset,batch_size=args.batch,num_workers=0,shuffle=False,collate_fn=keep_list)
    started=time.perf_counter()
    for b,samples in enumerate(loader):
        outfile=chunks/f"{b:05d}.jsonl"
        batch_ids=[int(s["image_id"]) for s in samples]
        assert batch_ids==ids[b*args.batch:(b+1)*args.batch]
        if outfile.exists():
            assert [json.loads(l)["id"] for l in outfile.read_bytes().splitlines()]==batch_ids
            continue
        geos=[s["geometry"] for s in samples]
        x=torch.stack([s["image"] for s in samples]).cuda().float()
        features=model.backbone(x)
        rows=[dict(id=int(s["image_id"]),class_labels=values(s["class_labels"]),gt_boxes=values(s["original_boxes"]),
                   gt_class=values(s["original_labels"]),crowd_boxes=values(s["crowd_boxes"]),
                   crowd_class=values(s["crowd_labels"])) for s in samples]
        for state,head in (("original",model.heads),("edited",edited)):
            outputs=head(features,geos)
            items=head.predict(outputs,geos,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
            evidence(rows,state,items,outputs,samples,geos,protocol["recipe"])
            del items,outputs
        tmp=outfile.with_suffix(".partial")
        with tmp.open("w",encoding="utf-8",newline="\n") as f:
            for r in rows:
                assert r["original"]["native"]["cls"]==r["edited"]["native"]["cls"]
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        tmp.replace(outfile)
        if b%10==0 or (b+1)*args.batch>=total:
            print("INFERENCE",min(total,(b+1)*args.batch),"/",total,round(time.perf_counter()-started,1),flush=True)
    with (args.out/"predictions.partial").open("wb") as target:
        for b in range(len(loader)):
            target.write((chunks/f"{b:05d}.jsonl").read_bytes())
    (args.out/"predictions.partial").replace(args.out/"predictions.jsonl")
    print("INFERENCE_DONE",total,flush=True)


def overlap_over_prediction(pred,crowd):
    if not len(crowd) or not len(pred):
        return np.zeros((len(pred),len(crowd)))
    overlap=(np.minimum(pred[:,None,2:],crowd[None,:,2:])-np.maximum(pred[:,None,:2],crowd[None,:,:2])).clip(min=0)
    area=(pred[:,2:]-pred[:,:2]).clip(min=0).prod(axis=1)
    return overlap.prod(axis=2)/np.maximum(area[:,None],1e-9)


def detection_records(pred,ps,labels,truth,crowd):
    """Match native score-sorted predictions as in VOC; otherwise crowd IoA can ignore unmatched predictions."""
    records=[]
    ious=box_iou(pred,truth)
    crowd_ioa=overlap_over_prediction(pred,crowd)
    used=set()
    for i in np.argsort(-ps,kind="stable"):
        best=int(ious[i].argmax()) if len(truth) else None
        if best is not None and ious[i,best]>=.5 and best not in used:
            used.add(best)
            status=1
        elif crowd_ioa.shape[1] and crowd_ioa[i].max()>=.5:
            status=-1
        else:
            status=0
        records.append((float(ps[i]),status))
    return records


def aggregate(out,exclusion):
    ids=json.loads((out/"protocol.json").read_bytes())["ids"]
    excluded=[] if exclusion is None else list(map(int,exclusion.read_text(encoding="utf-8-sig").split()))
    excluded=set(excluded)
    cls={};seg={};det={};count=np.zeros(20,np.int64);pos=np.zeros(20,np.int64)
    neg=np.zeros(20,np.int64);ignored=np.zeros(20,np.int64)
    cases=[s+"_"+m for s in STATES for m in MODES]
    for case in cases:
        cls[case]=np.zeros((3,20),dtype=np.int64)
        seg[case]=np.zeros(441,dtype=np.int64)
        det[case]=[[] for _ in VOC_CLASSES]
    seen=[];population=[];fgfree=0
    with (out/"predictions.jsonl").open(encoding="utf-8") as f:
        for l in f:
            r=json.loads(l)
            seen.append(r["id"])
            if r["id"] in excluded:
                continue
            population.append(r["id"])
            labels=np.asarray(r["class_labels"])
            fgfree+=int(not np.any(labels==1))
            pos+=labels==1;neg+=labels==-1;ignored+=labels==0
            gt=np.asarray(r["gt_boxes"],dtype=float).reshape(-1,4)
            gtlabels=np.asarray(r["gt_class"]);crowd=np.asarray(r["crowd_boxes"],dtype=float).reshape(-1,4)
            crowdlabels=np.asarray(r["crowd_class"])
            count+=np.bincount(gtlabels.astype(int),minlength=21)[1:]
            for state in STATES:
                p=r[state]
                boxes=np.asarray(p["box"],dtype=float).reshape(-1,4)
                boxlabels=np.asarray(p["box_class"],dtype=int)
                for mode in MODES:
                    pred=p[mode];case=state+"_"+mode
                    decisions=np.asarray(pred["cls"])
                    cls[case]+=np.stack([decisions&(labels==1),decisions&(labels==-1),~decisions&(labels==1)])
                    indices,v=pred["cm"]
                    seg[case][np.asarray(indices,dtype=int)]+=np.asarray(v,dtype=np.int64)
                    allscores=np.asarray(pred["scores"])
                    for c in np.unique(boxlabels):
                        subset=boxlabels==c
                        det[case][c-1].extend(detection_records(boxes[subset],allscores[subset],c,gt[gtlabels==c],crowd[crowdlabels==c]))
    assert seen==ids and excluded<=set(ids) and population
    metrics={}; perclass=[]
    for case in cases:
        tp,fp,fn=cls[case]
        f1=list(2*tp/np.maximum(1,2*tp+fp+fn))
        cm=seg[case].reshape(21,21)
        unions=cm.sum(1)+cm.sum(0)-cm.diagonal()
        iou=np.divide(cm.diagonal(),unions,out=np.full(21,np.nan),where=unions>0)
        aps=[]
        for i,name in enumerate(VOC_CLASSES):
            ranking=sorted(det[case][i],key=lambda t:-t[0])
            hits=np.array([v for _,v in ranking if v>=0],dtype=int)
            ctp=np.cumsum(hits);cfp=np.cumsum(1-hits)
            ap=voc_ap(ctp/count[i],ctp/np.maximum(1,ctp+cfp)) if count[i] else 0.
            aps.append(ap)
            perclass.append(dict(case=case,category=name,positive_images=int(pos[i]),negative_images=int(neg[i]),ignored_images=int(ignored[i]),
                  classification_tp=int(tp[i]),classification_fp=int(fp[i]),classification_fn=int(fn[i]),
                  gt_boxes=int(count[i]),detection_tp=int(hits.sum()),detection_fp=int(len(hits)-hits.sum()),
                  crowd_ignored_predictions=len(ranking)-len(hits),macro_f1_component=100*f1[i],
                  AP50=100*ap,semantic_IoU=100*iou[i+1],true_pixels=int(cm[i+1].sum()),intersection=int(cm[i+1,i+1]),union=int(unions[i+1])))
        f,ap,m=float(np.mean(f1)),float(np.mean(aps)),float(np.nanmean(iou))
        metrics[case]=dict(macro_F1=100*f,mAP50=100*ap,mIoU=100*m,mean=100*(f+ap+m)/3,background_IoU=100*iou[0])
    report=dict(count=len(population),excluded_ids=sorted(excluded),image_ids=population,no_positive_images=fgfree,
                valid_semantic_pixels=int(seg[cases[0]].sum()),semantic_pixels=seg[cases[0]].reshape(21,21).sum(1).tolist(),
                scores=metrics,predictions_sha256=sha(out/"predictions.jsonl"))
    assert all(int(s.sum())==report["valid_semantic_pixels"] for s in seg.values())
    save(out/"scores.json",report)
    for name,rows in [("scores.csv",[dict(case=k,**v) for k,v in metrics.items()]),("per_class.csv",perclass)]:
        with (out/name).open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("SCORES_DONE",report["count"],json.dumps(metrics),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images",type=Path,default=HERE/"data/val2017")
    cli.add_argument("--annotations",type=Path,default=HERE/"data/instances_val2017.json")
    cli.add_argument("--ids",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"output")
    cli.add_argument("--exclude",type=Path,default=HERE/"dedup/excluded_ids.txt")
    cli.add_argument("--batch",type=int,default=6)
    cli.add_argument("--infer-only",action="store_true")
    cli.add_argument("--score-only",action="store_true")
    args=cli.parse_args()
    if not args.score_only:
        infer(args)
    if not args.infer_only:
        aggregate(args.out,args.exclude)
