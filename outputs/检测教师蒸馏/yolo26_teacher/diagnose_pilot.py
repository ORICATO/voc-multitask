"""Replay YOLO26 pilot checkpoints on the fixed 200-image development split."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import train_yolo as training


VARIANTS = ("many_005","many_0001","one_005")
THRESHOLDS = {"all":None,"0001":.001,"005":.05}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_ema(path, epoch, history):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    require(ckpt["epoch"]+1 == epoch, f"Wrong epoch in {path}")
    cfg = ckpt["train_args"]
    require(Path(cfg["data"]).name=="pilot.yaml" and cfg["imgsz"]==832 and cfg["task"]=="detect",
            f"Checkpoint is outside the pilot: {path}")
    stored = float(ckpt["train_metrics"]["metrics/course_mAP50"])*100
    require(abs(stored-history["dev"]["map50"])<1e-6,f"Checkpoint AP differs from pilot history: {path}")
    model = ckpt["ema"].float().eval()
    head = model.model[-1]
    require(model.end2end and head.nc==20 and head.reg_max==1 and hasattr(head,"one2one_cv3")
            and model.names==dict(enumerate(training.NAMES)),"Expected the unfused VOC YOLO26l dual-head EMA")
    head.max_det=100
    head.agnostic_nms=False
    return model


def decode(model, images, check=False):
    """One backbone pass supplies both heads; their decoders use different box conventions."""
    head = model.model[-1]
    top_one, raw = model(images)
    model.end2end=False
    try:
        many = head._inference(raw["one2many"])
        if check:
            normal, _ = model(images)
            torch.testing.assert_close(many,normal,rtol=0,atol=0)
    finally:
        model.end2end=True
    return many,top_one


def original(rows, size):
    from ultralytics.utils import ops
    boxes = ops.scale_boxes((832,832),rows[:,:4].clone(),size)
    return dict(boxes=boxes.cpu().numpy(),scores=rows[:,4].cpu().numpy(),labels=rows[:,5].long().cpu().numpy()+1)


def coverage(pred, gt, thresholds):
    """Each GT is counted once if any same-class box overlaps it. Boxes may cover multiple GTs."""
    scores, labels = pred["scores"],pred["labels"]
    best = np.full(len(gt["labels"]), -np.inf, dtype=scores.dtype)
    for k,(label,box) in enumerate(zip(gt["labels"],gt["boxes"],strict=True)):
        same = labels==label
        boxes = pred["boxes"][same]
        if not len(boxes):
            continue
        intersection = np.maximum(0,np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2])).prod(1)
        areas = np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(1)
        union = areas+(box[2:]-box[:2]).prod()-intersection
        overlap = intersection >= .5*np.maximum(union,1.e-9)
        if overlap.any():
            best[k]=scores[same][overlap].max()
    result={}
    for name,floor in thresholds.items():
        hits = np.isfinite(best) if floor is None else best>floor
        candidates = len(scores) if floor is None else int((scores>floor).sum())
        result[name]=[int(hits.sum()),len(hits),candidates]
    return result


def accumulate(totals, prefix, pred, gt, thresholds):
    for suffix,counts in coverage(pred,gt,thresholds).items():
        key=prefix if suffix=="final" else prefix+"_"+suffix
        totals[key]=[old+new for old,new in zip(totals.get(key,[0,0,0]),counts,strict=True)]


@torch.inference_mode()
def replay(model, paths, targets, metric, device):
    import cv2
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms,ops

    model=model.to(device)
    resize=LetterBox((832,832),auto=False,stride=int(model.stride.max()))
    predictions={name:[] for name in VARIANTS}
    totals={}
    started=time.perf_counter()
    for start in range(0,len(paths),8):
        frames=[cv2.imread(str(p)) for p in paths[start:start+8]]
        require(all(f is not None for f in frames),"Unreadable dev JPEG")
        array=np.stack([resize(image=f) for f in frames])[...,::-1].transpose(0,3,1,2)
        images=torch.from_numpy(np.ascontiguousarray(array)).to(device).float().div_(255)
        many,one=decode(model,images,check=start==0)
        scores,labels=many[:,4:].max(1)
        dense=torch.cat((ops.xywh2xyxy(many[:,:4].transpose(1,2)),scores[...,None],labels[...,None]),dim=2)
        def suppressed(floor):
            # The pinned NMS writes xywh->xyxy in place. Each threshold needs independent coordinates.
            return nms.non_max_suppression(many.clone(),floor,.60,agnostic=False,nc=20,max_det=100,
                                           end2end=False,max_time_img=10.0)
        variants={"many_005":suppressed(.05),"many_0001":suppressed(.001),
                  "one_005":[d[d[:,4]>.05] for d in one]}
        for i,frame in enumerate(frames):
            size=frame.shape[:2]
            gt=targets[start+i]
            accumulate(totals,"many_dense",original(dense[i],size),gt,THRESHOLDS)
            accumulate(totals,"one_native_top100",original(one[i],size),gt,THRESHOLDS)
            for name,dets in variants.items():
                pred=original(dets[i],size)
                predictions[name].append(pred)
                accumulate(totals,name,pred,gt,{"final":None})
    result={}
    for name,rows in predictions.items():
        ap,classes=metric(rows,targets)
        result[name]=dict(map50=100*float(ap),per_class_ap50=dict(zip(training.NAMES,[100*float(x) for x in classes],
                                                                         strict=True)))
    candidate={key:dict(gt_hits=h,gt_total=t,recall_pct=100*h/t if t else None,box_count=c)
               for key,(h,t,c) in totals.items()}
    return dict(metrics=result,candidate_coverage=candidate,seconds=time.perf_counter()-started)


def files(args, report):
    paths={}
    for raw in args.checkpoint:
        number,sep,name=raw.partition("=")
        require(sep and number.isdigit() and int(number)>0 and name,f"Expected EPOCH=PATH: {raw}")
        epoch=int(number)
        require(epoch not in paths,f"Duplicate checkpoint for epoch {epoch}")
        paths[epoch]=Path(name)
    selected=report["selected_epoch"]
    picked=args.pilot_dir/"selected.pt"
    require(training.sha(picked)==report["selected_sha256"],"Selected checkpoint digest mismatch")
    if selected in paths:
        require(training.sha(paths[selected])==report["selected_sha256"],"Selected epoch supplied with different weights")
    paths[selected]=picked
    for epoch in (1, report["completed_epochs"]):
        paths.setdefault(epoch, args.pilot_dir/"checkpoints"/f"epoch{epoch}.pt")
    require(all(p.is_file() for p in paths.values()),f"Supply --checkpoint EPOCH=PATH for missing archived files: {paths}")
    return sorted(paths.items())


def compare(results):
    first=results["1"]
    ret={}
    for epoch,row in results.items():
        delta={k:row["metrics"][k]["map50"]-first["metrics"][k]["map50"] for k in VARIANTS}
        ret[epoch]=dict(delta_vs_epoch1_pp=delta,
                        change_in_epoch_gap_when_lowering_floor_pp=delta["many_0001"]-delta["many_005"],
                        change_in_epoch_gap_when_using_one_to_one_pp=delta["one_005"]-delta["many_005"],
                        class_delta_many_005_pp={k:row["metrics"]["many_005"]["per_class_ap50"][k]-
                                                  first["metrics"]["many_005"]["per_class_ap50"][k] for k in training.NAMES})
    return ret


def main():
    import ultralytics
    from ultralytics.utils.torch_utils import init_seeds
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pilot-dir","data","split","metrics-py","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--checkpoint",action="append",default=[],metavar="EPOCH=PATH")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--replay-tolerance-pp",type=float,default=.25)
    args=parser.parse_args()
    require(args.replay_tolerance_pp>=0 and np.isfinite(args.replay_tolerance_pp),"Invalid replay tolerance")
    require(ultralytics.__version__==training.VERSION,"Expected Ultralytics "+training.VERSION)
    require(not args.output.exists(),"Choose a new diagnostic JSON to preserve existing evidence")
    init_seeds(42,deterministic=True)
    args.stage="pilot"
    refs,raw,proof=training.datasets(args)
    paths=refs["val"]
    report_file=args.pilot_dir/"report.json"
    report=json.loads(report_file.read_bytes())
    cfg=report["config"]
    require(cfg["stage"]=="pilot" and cfg["data"]==proof and report["status"]=="complete"
            and len(paths)==200 and cfg["validation_images"]==200,"Expected completed fixed 200-image pilot")
    metric,metric_sha=training.course_metric(args.metrics_py)
    require(cfg["shared"]["course_metric_sha256"]==metric_sha and cfg["shared"]["pilot_predict"]==training.PREDICT
            and cfg["shared"]["batch"]==8,"Pilot metric, prediction settings or physical batch differs")
    targets=training.truths(raw,paths)
    history={r["epoch"]:r for r in report["history"]}
    results={}
    for epoch,path in files(args,report):
        require(epoch in history,f"Missing pilot history at epoch {epoch}")
        prior=history[epoch]["dev"]
        model=load_ema(path,epoch,history[epoch])
        row=replay(model,paths,targets,metric,args.device)
        score=row["metrics"]["many_005"]
        diff=score["map50"]-prior["map50"]
        per_class={k:score["per_class_ap50"][k]-v for k,v in zip(training.NAMES,prior["per_class_ap50"],strict=True)}
        row.update(checkpoint=str(path),sha256=training.sha(path),epoch=epoch,
                   pilot_replay=dict(recorded_map50=prior["map50"],replayed_map50=score["map50"],delta_pp=diff,
                                     per_class_delta_pp=per_class,within_tolerance=abs(diff)<=args.replay_tolerance_pp))
        results[str(epoch)]=row
        print("PILOT_DIAGNOSIS",epoch,score["map50"],diff,row["seconds"],flush=True)
        del model
        gc.collect()
    ok=all(r["pilot_replay"]["within_tolerance"] for r in results.values())
    out=dict(split="teacher_dev",images=len(paths),gt_instances=sum(len(t["labels"]) for t in targets),
             report_sha256=training.sha(report_file),metrics_sha256=metric_sha,data=proof,
             selected_epoch=report["selected_epoch"],device=args.device,ultralytics=ultralytics.__version__,
             batch=8,units="map50 and recall in percentage points",replay_tolerance_pp=args.replay_tolerance_pp,
             all_replays_within_tolerance=ok,
             protocol=dict(many_005="one-to-many FP32 class-wise NMS .60, score>.05, max_det=100",
                           many_0001="same predictions, score>.001",
                           one_005="one-to-one FP32 native top 100 class-anchor pairs then score>.05, no NMS",
                           many_dense="each pre-NMS anchor uses its highest-scoring class; all/.001/.05 use strict score floors",
                           one_native_top100="native one-to-one top 100, prior to score filtering; not all dense anchors",
                           coverage="each XML GT is covered by any same-class box with IoU>=.50; boxes may cover multiple GTs",
                           precision="pilot scores used live FP32 EMA; checkpoints archived EMA parameters in FP16 and are replayed in FP32"),
             epochs=results,comparisons=compare(results))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    training.write_json(args.output,out)
    if not ok:
        raise SystemExit("Saved diagnostic; baseline replay drift exceeds tolerance. Inspect before attribution.")


if __name__=="__main__":
    main()
