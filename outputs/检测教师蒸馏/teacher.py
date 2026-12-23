"""Detection-only ConvNeXtV2-B / FCOS teacher. Profile and train on the inner split."""
import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PRETRAINED_SHA = "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81"


def setup_imports(code):
    p = Path(code).resolve()
    sys.path[:0] = [str(p), str(p/"vendor")]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(path, value, binary=False):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".partial")
    if binary:
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


class Teacher(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        from backbone import build_backbone
        from voc_heads import DetectionHead
        self.backbone = build_backbone(str(pretrained) if pretrained else None,pretrained=pretrained is not None)
        self.detection = DetectionHead()

    def forward(self,images):
        return self.detection(self.backbone(images))


class DetectionData(Dataset):
    """Same native geometry and RGB normalization as VOCMultiTask, without other labels."""
    def __init__(self,data,ids,canvas,seed,epoch=None):
        self.base=Path(data)/"trainval"
        self.ids=list(ids)
        self.canvas,self.seed,self.epoch=canvas,seed,epoch

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,index):
        from data import MEAN,STD,read_boxes
        from voc_heads import ImageGeometry
        iid=self.ids[index]
        with Image.open(self.base/"trainval_images"/(iid+".jpg")) as f:
            im=f.convert("RGB")
        # A flip belongs to an (epoch, image) pair independently of worker lifetime.
        flip=self.epoch is not None and hashlib.sha256(f"{self.seed}/{self.epoch}/{iid}".encode()).digest()[0]<128
        g=ImageGeometry.letterbox((im.height,im.width),(self.canvas,self.canvas),flipped=flip)
        h,w=g.resized_size
        left,top=g.pad_xy
        rgb=np.asarray(im.resize((w,h),Image.Resampling.BILINEAR),np.float32)
        canvas=np.zeros((self.canvas,self.canvas,3),np.float32)
        canvas[top:top+h,left:left+w]=(rgb[:,::-1] if flip else rgb)/255.
        x=torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1)).contiguous()
        coords,classes=read_boxes(self.base/"trainval_annotations"/(iid+".xml"))
        raw=torch.tensor(coords,dtype=torch.float32).reshape(-1,4)
        boxes=g.voc_boxes_to_canvas(raw)
        labels=torch.tensor(classes,dtype=torch.long)
        return x,{"boxes":boxes,"labels":labels},g,iid


def collate(batch):
    x,t,g,i=zip(*batch)
    return torch.stack(x),list(t),list(g),list(i)


def loader(a,ids,epoch=None):
    training=epoch is not None
    order=torch.Generator().manual_seed(a.seed+(epoch or 0))
    return DataLoader(DetectionData(a.data,ids,a.canvas,a.seed,epoch),batch_size=a.batch if training else a.val_batch,
                      shuffle=training,num_workers=a.workers,pin_memory=a.device.startswith("cuda"),generator=order,
                      collate_fn=collate)


def split_ids(a):
    from data import split_ids as course_split
    official,val=course_split(a.data,42,.8)
    s=json.loads(Path(a.split).read_bytes())
    train,dev=s["teacher_train"],s["teacher_dev"]
    if not (len(train)==len(set(train))==1058 and len(dev)==len(set(dev))==200 and
            len(official)==len(set(official))==1258 and len(val)==315 and
            set(train).isdisjoint(dev) and set(train+dev)==set(official)==set(s["train"]) and
            set(official).isdisjoint(val) and set(s["validation"])==set(val)):
        raise ValueError("Invalid 1058/200 training-only teacher split")
    return train,dev


def sync(a):
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()


class TimeLimit(Exception):
    pass


def check_time(a):
    if a.deadline and time.time()>=a.deadline:
        raise TimeLimit


def autocast(a):
    # T4 does not provide native bfloat16 training. FP16 enables its tensor cores.
    return torch.autocast(device_type=a.device.split(":")[0],dtype=torch.float16,enabled=a.device.startswith("cuda"))


def optimizer_for(model,a):
    groups=[]
    for module,lr in ((model.backbone,5e-5),(model.detection,3e-4)):
        for apply_decay in (True,False):
            params=[p for p in module.parameters() if (p.ndim>1)==apply_decay]
            groups.append(dict(params=params,lr=lr,base_lr=lr,weight_decay=.05 if apply_decay else 0.))
    return torch.optim.AdamW(groups,foreach=False)


def train_epoch(model,a,ids,opt,scaler,epoch,profile=False):
    model.train()
    batches=loader(a,ids,epoch)
    n_batches=len(batches)
    warm=a.profile_warmup*a.accum if profile else 0
    limit=min(n_batches,warm+a.profile_steps*a.accum) if profile else n_batches
    if limit<=warm:
        raise ValueError("No timed batches left after warm-up")
    n_updates=math.ceil(n_batches/a.accum)
    sums={}
    n=attempts=skipped=0
    sync(a); begin=time.perf_counter(); measured=begin
    opt.zero_grad(set_to_none=True)
    for step,(images,targets,geometry,_) in enumerate(itertools.islice(batches,limit)):
        check_time(a)
        if step==warm and warm:
            sync(a); measured=time.perf_counter()
        window=step//a.accum
        n_micro=min(a.accum,limit-window*a.accum)
        schedule=(epoch-1)+(window+1)/n_updates
        factor=schedule if schedule<=1. else .5*(1+math.cos(math.pi*(schedule-1)/max(1,a.epochs-1)))
        for group in opt.param_groups:
            group["lr"]=group["base_lr"]*factor
        with autocast(a):
            outs=model(images.to(a.device,non_blocking=True))
        losses=model.detection.losses(outs,targets,geometry)
        loss=sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite FCOS loss at epoch {epoch}, step {step}")
        scaler.scale(loss/n_micro).backward()
        if (step+1)%a.accum==0 or step+1==limit:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=not scaler.is_enabled())
            prev=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if step>=warm:
                attempts+=1
                skipped+=int(scaler.get_scale()<prev)
        if step>=warm:
            n+=len(images)
            for name,v in losses.items():
                sums[name]=sums.get(name,0.)+float(v.detach())*len(images)
    sync(a)
    secs=time.perf_counter()-measured
    if not attempts or skipped==attempts:
        raise FloatingPointError("No successful optimizer updates in measured training interval")
    return dict(images=n,seconds=secs,images_per_second=n/secs,optimizer_steps=attempts-skipped,
                amp_skipped_steps=skipped,loss={k:v/n for k,v in sums.items()},lr=[g["lr"] for g in opt.param_groups])


@torch.inference_mode()
def evaluate(model,a,ids):
    from metrics import box_iou,detection_map
    model.eval()
    results=[];truths=[];seen=[];hits=tiny=0
    sync(a); start=time.perf_counter()
    for images,targets,geometry,names in loader(a,ids):
        check_time(a)
        # Evidence and students consume original FP32 inference scores.
        outs=model(images.to(a.device,non_blocking=True))
        pred=model.detection.predict(outs,geometry,score_threshold=.05,nms_iou=.60)
        for target,g,item in zip(targets,geometry,pred):
            t=dict(boxes=g.boxes_to_original(target["boxes"]).numpy(),labels=target["labels"].numpy())
            p={key:item[key].cpu().numpy() for key in ("boxes","labels","scores")}
            b=t["boxes"]
            small=(b[:,2:]-b[:,:2]).prod(1)/math.prod(g.original_size)<.01
            used=set()
            ious=box_iou(p["boxes"],b)
            for j in np.argsort(-p["scores"],kind="stable"):
                if p["scores"][j]<.50: break
                choices=np.flatnonzero(t["labels"]==p["labels"][j])
                if len(choices):
                    k=int(choices[np.argmax(ious[j,choices])])
                    if ious[j,k]>=.5 and k not in used: used.add(k)
            tiny+=int(small.sum()); hits+=sum(bool(small[k]) for k in used)
            results.append(p); truths.append(t)
        seen.extend(names)
    if seen!=list(ids): raise ValueError("Teacher evaluation ID order mismatch")
    ap,per_class=detection_map(results,truths)
    sync(a); secs=time.perf_counter()-start
    return dict(images=len(seen),seconds=secs,images_per_second=len(seen)/secs,tiny_hits=hits,tiny_total=tiny,
                map50=float(ap)*100,per_class_ap50=[100*float(v) for v in per_class])


def rng_state():
    return dict(python=random.getstate(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]: torch.cuda.set_rng_state_all(state["cuda"])


def publish_best(out,model,config,row):
    atomic(out/"best.pth",{"model":model.state_dict(),"epoch":row["epoch"],"config":config,
                           "metrics":row["dev"]},binary=True)


def run(a):
    setup_imports(a.code)
    train,dev=split_ids(a)
    init_hash=sha(a.pretrained)
    if init_hash!=PRETRAINED_SHA:
        raise ValueError(f"ImageNet initialization hash mismatch: {init_hash}")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.batch<1 or a.accum<1 or a.val_batch<1 or a.epochs<1 or a.profile_steps<1 or a.profile_warmup<0:
        raise ValueError("Invalid batch size, accumulation, epochs, or profile interval")
    check_time(a)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if a.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(a.device) if ":" in a.device else 0)
        torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=dict(seed=a.seed,canvas=a.canvas,epochs=a.epochs,batch=a.batch,accum=a.accum,val_batch=a.val_batch,
                pretrained_sha256=init_hash,split_sha256=sha(a.split),lr_backbone=5e-5,lr_detection=3e-4,
                weight_decay=.05,warmup_epochs=1.,train_images=len(train),dev_images=len(dev),
                eval_every=2,training_precision="fp16 AMP" if a.device.startswith("cuda") else "fp32",
                eval_precision="fp32",selection=["tiny_hits","map50"],metric_units="map50 in percentage points")
    out=a.out
    last=out/"last.pth"
    resume=a.action=="train" and last.is_file()
    model=Teacher(None if resume else a.pretrained).to(a.device)
    opt=optimizer_for(model,a); scaler=torch.amp.GradScaler("cuda",enabled=a.device.startswith("cuda"),init_scale=1024.)
    if a.action=="profile":
        if a.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
        tr=train_epoch(model,a,train,opt,scaler,1,profile=True)
        v=evaluate(model,a,dev[:min(len(dev),a.profile_val_images)])
        res=dict(batch=a.batch,accum=a.accum,val_batch=a.val_batch,train=tr,dev_sample=v,
                 train_images_per_second=tr["images_per_second"],dev_images_per_second=v["images_per_second"],
                 estimated_train_epoch_seconds=len(train)/tr["images_per_second"],
                 estimated_dev_eval_seconds=len(dev)/v["images_per_second"],
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith("cuda") else None,
                 device=torch.cuda.get_device_name() if a.device.startswith("cuda") else "CPU",config=config)
        atomic(out/"profile.json",res);print("PROFILE",json.dumps(res),flush=True);return
    history=[];best_epoch=None;best_score=None;first=1
    if resume:
        cp=torch.load(last,map_location="cpu",weights_only=True)
        if cp["config"]!=config: raise ValueError("Training protocol differs from saved checkpoint")
        model.load_state_dict(cp["model"],strict=True);opt.load_state_dict(cp["optimizer"]);scaler.load_state_dict(cp["scaler"])
        history=cp["history"];first=cp["epoch"]+1
        best_epoch=cp["best_epoch"];best_score=cp["best_score"]
        set_rng(cp["rng"]);del cp
        if best_epoch is not None and best_epoch==first-1:
            publish_best(out,model,config,history[-1])
        elif best_epoch is not None and not (out/"best.pth").is_file():
            raise ValueError("Previously selected teacher checkpoint is missing")
        atomic(out/"history.json",history)
    for epoch in range(first,a.epochs+1):
        check_time(a)
        row=dict(epoch=epoch,train=train_epoch(model,a,train,opt,scaler,epoch))
        improved=False
        if epoch%2==0 or epoch==a.epochs:
            row["dev"]=evaluate(model,a,dev)
            score=(row["dev"]["tiny_hits"],row["dev"]["map50"])
            improved=best_score is None or tuple(best_score)<score
            if improved: best_epoch,best_score=epoch,score
        history.append(row)
        atomic(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),
                         history=history,best_epoch=best_epoch,best_score=best_score,config=config,epoch=epoch),binary=True)
        if improved: publish_best(out,model,config,row)
        atomic(out/"history.json",history)
        print("EPOCH",json.dumps(row),flush=True)
        if a.stop_after_epoch and epoch>=a.stop_after_epoch: break


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("profile","train"))
    for name in ("code","data","split","pretrained","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    for name,default in [("epochs",12),("batch",2),("accum",1),("val-batch",4),("workers",2),
                         ("canvas",640),("seed",42),("profile-steps",8),("profile-warmup",2),
                         ("profile-val-images",16),("stop-after-epoch",0)]:
        cli.add_argument("--"+name,type=int,default=default)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--deadline",type=float,default=0,help="Unix time; only completed epochs are committed")
    a=cli.parse_args()
    try:
        run(a)
    except TimeLimit:
        print("DEADLINE: training/evaluation stopped. Last fully committed epoch is resumable.",flush=True)
        raise SystemExit(75)
    except torch.cuda.OutOfMemoryError as exc:
        print("CUDA_OOM",exc,flush=True)
        raise SystemExit(42)


if __name__=="__main__":
    main()
