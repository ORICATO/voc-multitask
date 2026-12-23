"""Additional ROI foreground supervision. Image IDs and labels are limited to train."""
import time,math,argparse,random,csv
import torch
from PIL import Image,ImageOps
from concurrent.futures import ThreadPoolExecutor
from rstudy import *
from focus import FocusHead

class Set:
    def __init__(self):
        protocol();self.names=ids("train");self.data=[]
        for n in self.names:
            g=annotation(n)
            with Image.open(image_path(n)) as image:
                self.data.append((image.convert("RGB"),Image.fromarray(seg_target(n)),g))
        print("training only",len(self.names),flush=True)
    def sample(self,i,rng,sz,k):
        im,y,g=self.data[i];w,h=im.size
        scale=sz/max(w,h)*rng.uniform(.69,1.)
        aspect=rng.uniform(.9,1.1);rw,rh=min(sz,round(w*scale*aspect)),min(sz,round(h*scale/aspect))
        x,y0=rng.integers(0,sz-rw+1),rng.integers(0,sz-rh+1)
        x=int(x);y0=int(y0)
        img=im.resize((rw,rh),Image.Resampling.BILINEAR)
        lab=y.resize((rw,rh),Image.Resampling.NEAREST)
        gt=g["boxes"].copy()
        gt[:,::2]*=rw/w;gt[:,1::2]*=rh/h
        if rng.random()<.5:
            img=ImageOps.mirror(img);lab=ImageOps.mirror(lab)
            gt[:,::2]=rw-gt[:,2::-2]
        gt+=np.array([x,y0,x,y0])
        canvas=Image.new("RGB",(sz,sz))
        labels=Image.new("L",(sz,sz),255)
        canvas.paste(img,(x,y0));labels.paste(lab,(x,y0))
        ok=np.flatnonzero((gt[:,2:]-gt[:,:2]).prod(1)>=32**2)
        if not len(ok):ok=np.arange(len(gt))
        ix=rng.choice(ok,k,replace=len(ok)<k)
        b=gt[ix];cls=g["labels"][ix].copy()
        wh=b[:,2:]-b[:,:2];amplitude=rng.choice([.035,.10,.20,.30],size=(k,1))
        center=(b[:,2:]+b[:,:2])*.5+wh*amplitude*rng.normal(size=wh.shape)
        half=wh*.5*np.exp((rng.normal(size=wh.shape)*amplitude*1.35).clip(-.8,.8))
        query=np.column_stack([center-half,center+half]).clip([x,y0,x,y0],[x+rw,y0+rh,x+rw,y0+rh]).astype(np.float32)
        bad=(query[:,2:]-query[:,:2]).min(1)<2
        query[bad]=b[bad]
        # Include random wrong foreground labels and displaced boxes as negatives.
        negatives=rng.random(k)<.13
        cls[negatives]=rng.integers(1,21,size=int(negatives.sum()))
        iou=(overlaps(query,gt)*(cls[:,None]==g["labels"])).max(1).astype(np.float32)
        return np.array(canvas),query/sz,cls,np.array(labels),iou
    def batch(self,group,seed,sz,k):
        rng=np.random.default_rng(seed)
        return [torch.from_numpy(np.stack(ch)) for ch in zip(*[self.sample(i,rng,sz,k) for i in group])]

def fit(a):
    device=torch.device('cuda');from settings import WEIGHT
    from predict_one import load_weights
    from cache_raw import setup
    setup();student=load_weights(WEIGHT,device).requires_grad_(False)
    torch.manual_seed(42);random.seed(42);torch.set_num_threads(3)
    backbone=student.backbone.to(memory_format=torch.channels_last)
    head=FocusHead().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.025,fused=True)
    data=Set()
    out=WORK/a.run;out.mkdir(parents=True,exist_ok=True)
    assert not (out/"history.csv").exists()
    write(out/"train.json",dict(**vars(a),params=sum(p.numel() for p in head.parameters()),base=SHA,
          train_ids_hash=LISTS['train'],seed=42,loss="mask BCE + 0.8 dice + 0.4 region quality"))
    steps=math.ceil(len(data.names)/a.batch)
    mean=torch.tensor([.485,.456,.406],device=device)
    std=torch.tensor([.229,.224,.225],device=device)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool,(out/"history.csv").open("w",encoding='utf-8-sig',newline="") as log:
        wr=csv.writer(log);wr.writerow(["epoch","loss","bce","dice","quality","lr","elapsed"])
        for ep in range(1,a.epochs+1):
            order=list(range(len(data.names)));random.Random(42+ep).shuffle(order)
            pending={};running=torch.zeros(3,device=device)
            def queue(step):
                if step<steps:
                    group=order[step*a.batch:(step+1)*a.batch]
                    pending[step]=pool.submit(data.batch,group,42+ep*10000+step,a.side,a.n)
            for i in range(3):queue(i)
            for j in range(steps):
                pixels,boxes,cats,mask,iou=pending.pop(j).result();queue(j+3)
                x=pixels.to(device,non_blocking=True).float()/255.
                gain=torch.rand((len(x),1,1,1),device=device)*.34+.83
                jitter=torch.rand((len(x),1,1,3),device=device)*.14+.93
                x=(((x*gain*jitter).clamp(0,1)-mean)/std).permute(0,3,1,2)
                k=(ep-1)*steps+j
                lr=a.lr*min(1.,(k+5)/120)*(.055+.945*(1+math.cos(math.pi*k/(steps*a.epochs)))*.5)
                for grp in opt.param_groups:grp["lr"]=lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():feats=backbone(x)
                    parts=head.loss(feats,boxes.to(device),cats.to(device),mask.to(device),iou.to(device))
                loss=parts[0]+.8*parts[1]+.4*parts[2]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                running+=parts.detach()*len(x)
            b,d,q=(running/len(data.names)).tolist()
            elapsed=round(time.monotonic()-start,1)
            wr.writerow([ep,b+.8*d+.4*q,b,d,q,lr,elapsed]);log.flush()
            print(ep,round(b+.8*d+.4*q,4),elapsed,flush=True)
            if ep in (4,8,12,16,20,24,a.epochs):
                tmp=out/"temp.pth"
                torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},tmp)
                tmp.replace(out/f"focus_{ep:02d}.pth")
    write(out/"complete.json",dict(epochs=ep,steps=steps*ep,seconds=elapsed,peak_cuda=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="focus")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--n",type=int,default=6)
    p.add_argument("--side",type=int,default=416)
    p.add_argument("--lr",type=float,default=.0006)
    p.add_argument("--epochs",type=int,default=20)
    fit(p.parse_args())

