"""Re-evaluate native foreground/background margins on epoch-21 training images only."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from extract9 import NATIVE_SHA, sha


HERE = Path(__file__).resolve().parent
ROOT = Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
BASE = HERE/"output"
OUT = HERE/"margins_output"
SHIFTS = (.25,.50,1.)
NAMES = ("small","medium","large","ambiguous_or_outside")
FIELDS = ("gt","native_to_bg","true_is_best_fg_when_to_bg","recovered_025","recovered_050","recovered_100",
          "to_wrong_fg_025","to_wrong_fg_050","to_wrong_fg_100")


def restored_scores(sample, geo):
    scores = F.interpolate(sample[None].float(), size=geo.canvas_size,mode="bilinear",align_corners=False)
    left,top = geo.pad_xy
    h,w = geo.resized_size
    content = scores[:,:,top:top+h,left:left+w]
    assert not geo.flipped
    return F.interpolate(content,size=geo.original_size,mode="bilinear",align_corners=False)[0]


def ownership(gt, boxes, labels):
    result = np.full(gt.shape,3,dtype=np.uint8)
    h,w=gt.shape
    for c in np.unique(labels):
        group = boxes[labels==c]
        coverage = np.zeros(gt.shape,np.uint16)
        for x,y,r,b in group:
            coverage[y:b,x:r]+=1
        exclusive=(gt==c)&(coverage==1)
        for x,y,r,b in group:
            frac=(r-x)*(b-y)/(h*w)
            view=result[y:b,x:r]
            view[exclusive[y:b,x:r]]=0 if frac<.05 else 1 if frac<.20 else 2
    return result


def compare_truth(sample, raw, geo):
    scores = restored_scores(raw,geo)
    fg,idx=scores[1:].max(0)
    bg=scores[0]
    # Ties go to the background (channel index 0). Shifts operate on original-image scores.
    changed=torch.stack([(bg-s)<fg for s in (0.,*SHIFTS)])
    best=(idx+1).to(torch.uint8).cpu().numpy()
    pred_native_fg,d25,d50,d100=changed.cpu().numpy()
    gt=sample["original_mask"].numpy()
    boxes=np.rint(sample["original_boxes"].numpy()).astype(int)
    label=sample["original_labels"].numpy()
    bins=ownership(gt,boxes,label)
    valid=(gt>0)&(gt<21)
    hit=(gt==best)
    missed=valid & ~pred_native_fg
    shifts=(d25,d50,d100)
    # All size and class counts use only positive ground truth pixels. [0] is not used.
    group=gt.astype(np.int16)*4+bins
    masks=[valid,missed,missed&hit]+[missed&hit&d for d in shifts]+[missed&~hit&d for d in shifts]
    counts=np.stack([np.bincount(group[m],minlength=84).reshape(21,4) for m in masks],axis=-1)
    background=gt==0
    protected=background & ~pred_native_fg
    new=np.array([background.sum(),(background&pred_native_fg).sum(),*(np.count_nonzero(protected&d) for d in shifts)],np.int64)
    return counts,new


@torch.inference_mode()
def main():
    sys.path[:0]=[str(ROOT/"基线（不包括权重）"/"_train"),str(HERE.parent/"clean_plant3_local_replay"/"vendor")]
    from backbone import build_backbone
    from model import MultiTaskModel
    from voc_heads import MultiTaskHeads,VOC_CLASSES
    from data import VOCMultiTask,collate,split_ids
    meta=json.loads((BASE/"meta.json").read_bytes())
    ids=meta["ids"]
    weights=HERE.parent/"epoch21_cloud_review"/"best_epoch21_model.pth"
    assert sha(weights)==meta["checkpoint_sha256"]==NATIVE_SHA
    assert all(sha(BASE/(k+".csv"))==meta["sha256"][k] for k in ("seg","seg_image"))
    ckpt=torch.load(weights,map_location="cpu",weights_only=True)
    cfg=ckpt["args"]
    train,official=split_ids(ROOT/"VOCdataset",cfg["seed"],cfg["train_ratio"])
    assert ids==train and len(ids)==1258 and not set(ids)&set(official)
    ds=VOCMultiTask(ROOT/"VOCdataset",ids,train=False,canvas=cfg["canvas"],with_original=True)
    loader=torch.utils.data.DataLoader(ds,batch_size=meta["batch"],shuffle=False,num_workers=0,collate_fn=collate)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(ckpt["model"],strict=True)
    del ckpt
    model.cuda().float().eval().requires_grad_(False)
    all_counts=np.zeros((21,4,len(FIELDS)),np.int64)
    background=np.zeros(5,np.int64)
    halves=[np.zeros_like(all_counts),np.zeros_like(all_counts)]
    bg_halves=[np.zeros_like(background),np.zeros_like(background)]
    seen=[]
    OUT.mkdir(exist_ok=True)
    print("MARGINS_START",flush=True)
    for step,(images,_,geos,samples) in enumerate(loader):
        logits=model.heads.segmentation(model.backbone(images.cuda().float()))
        for z,g,s in zip(logits,geos,samples,strict=True):
            image_id=s["image_id"]
            ns,back=compare_truth(s,z,g)
            half=hashlib.sha256(image_id.encode()).digest()[0]%2
            all_counts+=ns
            background+=back
            halves[half]+=ns
            bg_halves[half]+=back
            seen.append(image_id)
        if step%12==0 or len(seen)==len(ids):
            print("MARGINS_PROGRESS",len(seen),flush=True)
    assert seen==ids
    expected=np.zeros((21,3,2),np.int64)
    with (BASE/"seg.csv").open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            i=VOC_CLASSES.index(r["class_name"])+1
            a=float(r["area_frac"])
            k=0 if a<.05 else 1 if a<.20 else 2
            expected[i,k]+=(int(r["gt_px"]),int(r["bg_px"]))
    expected_all=np.zeros((21,2),np.int64)
    true_bg=native_bg_fp=0
    with (BASE/"seg_image.csv").open(newline="",encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            i=VOC_CLASSES.index(r["class_name"])+1
            expected_all[i]+=(int(r["gt_px"]),int(r["bg_px"]))
            if i==1:
                true_bg+=int(r["gt_background_px"])
            native_bg_fp+=int(r["reverse_bg_px"])
    assert np.array_equal(expected,all_counts[:,:3,:2]),(all_counts[:,:3,:2]-expected).tolist()
    assert np.array_equal(expected_all,all_counts[:,:,:2].sum(1))
    assert (true_bg,native_bg_fp)==tuple(background[:2])
    fields_bg=("gt_background_px","native_bg_to_fg","new_bg_to_fg_025","new_bg_to_fg_050","new_bg_to_fg_100")
    rows=[]
    def asdict(keys,vals):
        return dict(zip(keys,map(int,vals),strict=True))
    for split,cs in zip(("full","A","B"),(all_counts,*halves),strict=True):
        for k,size in enumerate(NAMES):
            for c,name in enumerate(("ALL",*VOC_CLASSES)):
                v=cs[c,k] if c else cs[:,k].sum(0)
                rows.append(dict(split=split,size=size,class_name=name,**asdict(FIELDS,v)))
    with (OUT/"by_class_size.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary=dict(train_n=len(train),official_excluded_n=len(official),classes=VOC_CLASSES,shifts=SHIFTS,
                 checkpoint_sha256=NATIVE_SHA,source_sha256=sha(Path(__file__)),baseline_meta_sha256=sha(BASE/"meta.json"),
                 input_precision="FP32",device=torch.cuda.get_device_name(),batch=meta["batch"],pixel_audit_exact=True,
                 true_background={s:asdict(fields_bg,v) for s,v in zip(("full","A","B"),(background,*bg_halves),strict=True)},
                 body={k:asdict(FIELDS,all_counts[:,i].sum(0)) for i,k in enumerate(NAMES)},
                 all_semantic=asdict(FIELDS,all_counts.sum((0,1))),
                 by_class_size_sha256=sha(OUT/"by_class_size.csv"))
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print("MARGINS_DONE",summary["body"],summary["true_background"],flush=True)


if __name__=="__main__":
    main()
