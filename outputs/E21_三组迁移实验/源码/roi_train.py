"""Learn medium and large box refinement on E21 features and E21 predictions."""
from concurrent.futures import ThreadPoolExecutor
import random,time,math,csv,argparse
import numpy as np
from PIL import Image,ImageOps
import torch
from settings import WORK,ROOT,ids,check_splits,image_path,area512,digest,write
from protocol import get,target
from val_metrics import overlaps
from roi import RegionHead,coords
from edge_input import selected
from study import base_net,S_SHA
from voc_kd_inputs.voc_heads import ImageGeometry

class Dataset:
    def __init__(self):
        check_splits()
        self.ids=ids("train")
        self.pool={}
        self.original=[]
        for i,sid in enumerate(self.ids):
            with Image.open(image_path(sid)) as f:self.original.append(f.convert("RGB"))
            for view in ("train","jitter"):
                d=get(sid,view,["shape","boxes","scores"])
                boxes=d["boxes"][selected(d)]
                self.pool[view,i]=(boxes,target(sid,view))
        print("training inputs",len(self.ids),flush=True)

    def one(self,i,rng,side,n):
        flip=rng.random()<.5
        view="jitter" if flip else "train"
        pool,g=self.pool[view,i]
        boxes=g["boxes"];labels=g["labels"]
        im=self.original[i]
        if flip:im=ImageOps.mirror(im)
        h,w=g["shape"]
        ratio=side/max(h,w)*rng.uniform(.70,1.0)
        rw,rh=max(1,round(w*ratio)),max(1,round(h*ratio))
        x,y=int((side-rw)*rng.uniform(.1,.9)),int((side-rh)*rng.uniform(.1,.9))
        geo=ImageGeometry((h,w),(rh,rw),(side,side),(x,y))
        canvas=np.zeros((side,side,3),dtype=np.uint8)
        canvas[y:y+rh,x:x+rw]=np.asarray(im.resize((rw,rh),Image.Resampling.BILINEAR))
        count=min(len(pool),n//2)
        top=min(count,5)
        real=np.r_[pool[:top],pool[rng.choice(np.arange(top,len(pool)),count-top,replace=False)]]
        eligible=np.flatnonzero(area512(boxes,g["shape"])>=56**2)
        number=n-count
        if not len(eligible):
            eligible=np.arange(len(boxes))
        assert len(eligible)
        b=boxes[rng.choice(eligible,number)]
        wh=b[:,2:]-b[:,:2]
        std=rng.choice([.05,.10,.15,.25,.35],(number,1))
        center=(b[:,:2]+b[:,2:])*.5+rng.standard_normal(wh.shape)*std*wh
        half=wh*.5*np.exp((rng.standard_normal(wh.shape)*std*1.35).clip(-.7,.7))
        jitter=np.column_stack([center-half,center+half]).clip(0,[w,h,w,h]).astype(np.float32)
        bad=(jitter[:,2:]-jitter[:,:2]).min(1)<2
        jitter[bad]=b[bad]
        reg=np.r_[real,jitter]
        ov=overlaps(reg,boxes)
        match=ov.argmax(1);iou=ov.max(1)
        wh=np.maximum(1,reg[:,2:]-reg[:,:2])
        delta=(boxes[match]-reg)/np.column_stack([wh,-wh])
        return canvas,coords(reg,geo),np.column_stack([labels[match],iou,delta]).astype(np.float32)

    def batch(self,group,seed,side,n):
        rng=np.random.default_rng(seed)
        items=[self.one(i,rng,side,n) for i in group]
        return [torch.from_numpy(np.stack(array)) for array in zip(*items,strict=True)]

def train(args):
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda')
    student=base_net(device)
    backbone=student.student.backbone.to(memory_format=torch.channels_last)
    head=RegionHead().to(device,memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=.02,fused=True)
    data=Dataset()
    folder=WORK/args.run
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/"history.csv").exists()
    n=sum(p.numel() for p in head.parameters())
    write(folder/"train.json",dict(**vars(args),parameters=n,train_ids_hash=digest(ROOT/"train_ids.txt"),
              seed=42,base=S_SHA,device=torch.cuda.get_device_name(),loss="box+1.5*quality+0.65*category"))
    steps=math.ceil(len(data.ids)/args.batch)
    mean=torch.tensor([.485,.456,.406],device=device)
    sigma=torch.tensor([.229,.224,.225],device=device)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool,(folder/"history.csv").open("w",encoding="utf-8-sig",newline="") as log:
        wr=csv.writer(log);wr.writerow(["epoch","edge","quality","category","lr","elapsed"])
        for ep in range(1,args.epochs+1):
            order=list(range(len(data.ids)))
            random.Random(42+ep).shuffle(order)
            pending={};running=torch.zeros(3,device=device)
            def queue(step):
                if step<steps:
                    group=order[step*args.batch:(step+1)*args.batch]
                    pending[step]=pool.submit(data.batch,group,42+ep*10000+step,args.side,args.regions)
            for i in range(3):queue(i)
            for j in range(steps):
                pixels,rois,truth=pending.pop(j).result();queue(j+3)
                x=pixels.to(device,non_blocking=True).float()/255.
                gain=torch.rand((len(x),1,1,1),device=device)*.34+.83
                jitter=torch.rand((len(x),1,1,3),device=device)*.14+.93
                x=(((x*gain*jitter).clamp(0,1)-mean)/sigma).permute(0,3,1,2)
                k=(ep-1)*steps+j
                lr=args.lr*min(1.,(k+5)/150)*(.1+.9*(1+math.cos(math.pi*k/(steps*args.epochs)))*.5)
                for grp in optimizer.param_groups:grp["lr"]=lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():feats=backbone(x)
                    loss=head.losses(feats,rois.to(device),truth.to(device))
                (loss[0]+1.5*loss[1]+.65*loss[2]).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                running+=loss.detach()*len(x)
                if ep==1 and j in [0,30,99]:print(j,loss.detach().tolist(),round(time.monotonic()-start,1),flush=True)
            stats=(running/len(data.ids)).tolist()
            elapsed=round(time.monotonic()-start,1)
            wr.writerow([ep,*stats,lr,elapsed]);log.flush()
            print(ep,*[round(x,4) for x in stats],elapsed,flush=True)
            if ep in (2,4,8,12,16,20,24,args.epochs):
                tmp=folder/"temp.pth"
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},tmp)
                tmp.replace(folder/f"roi_{ep:02d}.pth")
    write(folder/"complete.json",dict(epochs=ep,steps=steps*ep,seconds=elapsed,peak_cuda=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--side",type=int,default=448)
    p.add_argument("--regions",type=int,default=24)
    p.add_argument("--lr",type=float,default=.0006)
    p.add_argument("--run",default="roi")
    train(p.parse_args())

