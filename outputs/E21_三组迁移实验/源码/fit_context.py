"""Train only the class-prototype decoder. Freeze E21."""
import random,argparse,time,csv,math
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps
import numpy as np
import torch
from settings import ROOT,WORK,DATA,image_path,ids,check_splits,digest,write
from rstudy import frozen_plus,SHA,protocol
from prototype import ContextHead,losses

class Views:
    def __init__(self):
        protocol()
        self.ids=ids("train")
        self.items=[]
        counts=np.zeros(21,dtype=np.int64)
        for sid in self.ids:
            with Image.open(image_path(sid)) as src:im=src.convert("RGB")
            with Image.open(DATA/"trainval"/"trainval_segmentations"/(sid+".png")) as src:
                m=np.array(src,dtype=np.uint8)
            counts+=np.bincount(m.ravel(),minlength=256)[:21]
            self.items.append((im,Image.fromarray(m)))
        # Gently inverse-weight rare pixels, with per-class caps.
        self.weights=np.clip((np.median(counts[1:])/counts)**.35,.35,2.6).astype(np.float32)
        print("Training only",len(self.items),self.weights,flush=True)
    def sample(self,i,rng,sz):
        im,ma=self.items[i]
        w,h=im.size
        scale=math.exp(rng.uniform(math.log(.71),math.log(1.8)))*sz/max(w,h)
        ratio=rng.uniform(.85,1.15)
        nw=max(1,round(scale*ratio*w));nh=max(1,round(scale*h/ratio))
        image=im.resize((nw,nh),Image.Resampling.BILINEAR)
        mask=ma.resize((nw,nh),Image.Resampling.NEAREST)
        if rng.random()<.5:
            image=ImageOps.mirror(image);mask=ImageOps.mirror(mask)
        x=round((sz-nw)*rng.uniform(.05,.95));y=round((sz-nh)*rng.uniform(.05,.95))
        out=Image.new("RGB",(sz,sz))
        lab=Image.new("L",(sz,sz),255)
        out.paste(image,(x,y));lab.paste(mask,(x,y))
        return np.array(out),np.array(lab)
    def batch(self,group,seed,sz):
        rng=random.Random(seed)
        mats=[self.sample(i,rng,sz) for i in group]
        return [torch.from_numpy(np.stack(ch)) for ch in zip(*mats)]

def run(args):
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda')
    from settings import WEIGHT
    from predict_one import load_weights
    from cache_raw import setup
    setup();student=load_weights(WEIGHT,device).requires_grad_(False)
    model=student.backbone.to(memory_format=torch.channels_last)
    head=ContextHead().to(device,memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=.025,fused=True)
    data=Views()
    weights=torch.tensor(data.weights,device=device)
    folder=WORK/args.run
    folder.mkdir(exist_ok=True,parents=True)
    assert not (folder/"history.csv").exists()
    n=sum(p.numel() for p in head.parameters())
    write(folder/"train.json",dict(**vars(args),params=n,train_ids_hash=digest(ROOT/"train_ids.txt"),
           weights=data.weights,seed=42,base=SHA,device=torch.cuda.get_device_name(),loss="weighted CE + 0.75 Tversky + 0.4 (coarse CE + 0.5 tag BCE)"))
    steps=math.ceil(len(data.ids)/args.batch)
    mean=torch.tensor([.485,.456,.406],device=device)
    std=torch.tensor([.229,.224,.225],device=device)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool,(folder/"history.csv").open("w",encoding="utf-8-sig",newline="") as log:
        wr=csv.writer(log);wr.writerow(["epoch","ce","region","aux","lr","elapsed"])
        for ep in range(1,args.epochs+1):
            order=list(range(len(data.ids)))
            random.Random(42+ep).shuffle(order)
            pending={};running=torch.zeros(3,device=device)
            def queue(step):
                if step<steps:
                    group=order[step*args.batch:(step+1)*args.batch]
                    pending[step]=pool.submit(data.batch,group,42+ep*10000+step,args.side)
            for i in range(3):queue(i)
            for j in range(steps):
                pixels,mask=pending.pop(j).result();queue(j+3)
                x=pixels.to(device,non_blocking=True).float()/255.
                mask=mask.to(device)
                if ep<=args.epochs*.75 and random.random()<.42:
                    # Fold a rectangle of the adjacent training image into the current view.
                    size=args.side
                    h=random.randint(size//3,3*size//4);w=random.randint(size//3,3*size//4)
                    x0=random.randrange(size-w);y0=random.randrange(size-h)
                    for arr in (mask,x):
                        block=arr[:,y0:y0+h,x0:x0+w]
                        block.copy_(block.roll(1,0))
                gain=torch.rand((len(x),1,1,1),device=device)*.42+.79
                jitter=torch.rand((len(x),1,1,3),device=device)*.18+.91
                x=(((x*gain*jitter).clamp(0,1)-mean)/std).permute(0,3,1,2)
                k=(ep-1)*steps+j
                lr=args.lr*min(1.,(k+5)/120)*(.055+.945*(1+math.cos(math.pi*k/(steps*args.epochs)))*.5)
                for grp in optimizer.param_groups:grp["lr"]=lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():feats=model(x)
                    raw=head(feats)
                parts=losses(raw,mask,weights)
                (parts[0]+.75*parts[1]+.4*parts[2]).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                running+=parts.detach()*len(x)
            stats=(running/len(data.ids)).tolist()
            elapsed=round(time.monotonic()-start,1)
            wr.writerow([ep,*stats,lr,elapsed]);log.flush()
            print(ep,*[round(x,4) for x in stats],elapsed,flush=True)
            if ep in (4,8,12,16,20,24,args.epochs):
                tmp=folder/"temp.pth"
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},tmp)
                tmp.replace(folder/f"context_{ep:02d}.pth")
    write(folder/"complete.json",dict(epochs=ep,steps=steps*ep,seconds=elapsed,peak_cuda=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--side",type=int,default=448)
    p.add_argument("--lr",type=float,default=.00065)
    p.add_argument("--run",default="context")
    run(p.parse_args())
