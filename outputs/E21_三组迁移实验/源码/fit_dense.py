"""Train only the additional dense head. Does not read images or annotations outside the training partition."""
from concurrent.futures import ThreadPoolExecutor
import argparse,random,csv,time,math,sys
import torch
from PIL import Image,ImageOps
import numpy as np
from rstudy import ROOT,WORK,ids,image_path,annotation,area512,protocol,LISTS,SHA,write,frozen_plus
from dense import DistributionHead,losses

class Views:
    def __init__(self):
        protocol()
        self.names=ids('train')
        self.labels=[annotation(n) for n in self.names]
        self.data=[];self.rare=[]
        histogram=np.bincount(np.concatenate([g['labels'] for g in self.labels]),minlength=21)
        for i,(sid,g) in enumerate(zip(self.names,self.labels)):
            with Image.open(image_path(sid)) as img:self.data.append(img.convert("RGB"))
            if (histogram[g["labels"]]<=105).any() or len(g["labels"])>=4:self.rare.append(i)
        print("Training",len(self.names),"images; upsample pool",len(self.rare),flush=True)

    def one(self,main,side,mosaic,rng):
        xcut=int(side*rng.uniform(.36,.64));ycut=int(side*rng.uniform(.36,.64))
        regions=[(0,0,xcut,ycut),(xcut,0,side,ycut),(0,ycut,xcut,side),(xcut,ycut,side,side)] if rng.random()<mosaic else [(0,0,side,side)]
        imgs=Image.new("RGB",(side,side))
        boxes=[];tags=[]
        for j,(x0,y0,x1,y1) in enumerate(regions):
            i=main if not j else (rng.choice(self.rare) if rng.random()<.5 else rng.randrange(len(self.data)))
            g=self.labels[i];im=self.data[i];w,h=im.size
            tw=x1-x0;th=y1-y0
            scale=min(tw/w,th/h)*(math.exp(rng.uniform(math.log(.78),math.log(1.48))) if len(regions)==1 else rng.uniform(.98,1.9))
            r=rng.uniform(.92,1.09)
            nw,nh=max(2,round(scale*r*w)),max(2,round(scale*h/r))
            img=im.resize((nw,nh),Image.Resampling.BILINEAR)
            b=g["boxes"].copy()
            b[:,::2]*=nw/w;b[:,1::2]*=nh/h
            if rng.random()<.50:
                img=ImageOps.mirror(img);b[:,::2]=nw-b[:,2::-2]
            dx=round((tw-nw)*rng.uniform(.1,.9));dy=round((th-nh)*rng.uniform(.1,.9))
            img=img.crop((max(0,-dx),max(0,-dy),min(nw,tw-dx),min(nh,th-dy)))
            imgs.paste(img,(x0+max(dx,0),y0+max(dy,0)))
            b[:,::2]+=x0+dx;b[:,1::2]+=y0+dy
            area=(b[:,2:]-b[:,:2]).prod(1)
            b[:,::2]=b[:,::2].clip(x0,x1);b[:,1::2]=b[:,1::2].clip(y0,y1)
            span=b[:,2:]-b[:,:2]
            ok=(span.min(1)>3)&(span.prod(1)>.27*area)
            boxes.append(b[ok]);tags.append(g["labels"][ok]-1)
        return np.array(imgs),np.concatenate(boxes),np.concatenate(tags)
    def batch(self,group,side,mosaic,seed):
        rng=random.Random(seed)
        part=[self.one(i,side,mosaic,rng) for i in group]
        n=max(1,max(len(t) for _,_,t in part))
        b=np.zeros((len(part),n,4),np.float32);c=np.full((len(part),n),-1,dtype=np.int64)
        for i,(_,a,t) in enumerate(part):b[i,:len(t)]=a;c[i,:len(t)]=t
        return torch.from_numpy(np.stack([z[0] for z in part])),torch.from_numpy(b),torch.from_numpy(c)

def run(a):
    device=torch.device('cuda')
    from settings import WEIGHT
    from predict_one import load_weights
    from cache_raw import setup
    setup();student=load_weights(WEIGHT,device).requires_grad_(False)
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(3)
    # Training uses the backbone only. The original FP32 E21 remains unchanged on disk.
    backbone=student.backbone.to(memory_format=torch.channels_last)
    head=DistributionHead().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.025,fused=True)
    data=Views()
    folder=WORK/a.run;folder.mkdir(parents=True,exist_ok=True)
    if (folder/"history.csv").exists():raise FileExistsError(folder)
    parameters=sum(p.numel() for p in head.parameters())
    write(folder/"train.json",dict(**vars(a),backbone="frozen",parameters=parameters,train_ids_hash=LISTS["train"],
                training_images=len(data.names),seed=42,base=SHA,device=torch.cuda.get_device_name(),loss="cls + 3*GIoU + 0.75*DFL"))
    mean=torch.tensor([.485,.456,.406],device=device)
    std=torch.tensor([.229,.224,.225],device=device)
    steps=math.ceil(len(data.names)/a.batch)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool,(folder/"history.csv").open("w",encoding='utf-8-sig',newline="") as log:
        wr=csv.writer(log);wr.writerow(["epoch","loss","cls","giou","dfl","lr","elapsed"])
        for ep in range(1,a.epochs+1):
            order=list(range(len(data.names)))
            rng=random.Random(42+ep);rng.shuffle(order)
            mosaic=.36 if ep<=a.epochs*.75 else .08
            pending={};running=torch.zeros(3,device=device)
            def queue(step):
                if step<steps:
                    group=order[step*a.batch:(step+1)*a.batch]
                    side=rng.choice([384,448,512]) if ep<a.epochs-3 else 512
                    pending[step]=pool.submit(data.batch,group,side,mosaic,42+ep*10000+step)
            for i in range(3):queue(i)
            for j in range(steps):
                pixels,boxes,cats=pending.pop(j).result();queue(j+3)
                x=pixels.to(device,non_blocking=True).float()/255.
                gain=torch.rand((len(x),1,1,1),device=device)*.38+.81
                jitter=torch.rand((len(x),1,1,3),device=device)*.16+.92
                x=(((x*gain*jitter).clamp(0,1)-mean)/std).permute(0,3,1,2)
                k=(ep-1)*steps+j
                lr=a.lr*min(1.,(k+5)/180)*(.05+.95*(1+math.cos(math.pi*k/(steps*a.epochs)))*.5)
                for grp in opt.param_groups:grp["lr"]=lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():feats=backbone(x)
                    output=head(feats)
                parts=losses(output,boxes.to(device),cats.to(device),min(k/(steps*4.),1.))
                loss=parts[0]+3.*parts[1]+.75*parts[2]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                running+=parts.detach()*len(x)
                if ep==1 and j in [0,30,99]:print(j,parts.detach().tolist(),round(time.monotonic()-start,1),flush=True)
            c,b,d=(running/len(data.names)).tolist()
            elapsed=round(time.monotonic()-start,1)
            wr.writerow([ep,c+3*b+.75*d,c,b,d,lr,elapsed]);log.flush()
            print(ep,"loss",round(c+3*b+.75*d,4),"components",*[round(x,4) for x in (c,b,d)],elapsed,flush=True)
            if ep in (4,8,12,16,20,24,28,32,36,a.epochs):
                tmp=folder/"temp.pth"
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},tmp)
                tmp.replace(folder/f"dense_{ep:02d}.pth")
    write(folder/"complete.json",dict(epochs=ep,steps=steps*ep,seconds=elapsed,peak_cuda=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=32)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--lr",type=float,default=.0008)
    p.add_argument("--run",default="dense")
    run(p.parse_args())

