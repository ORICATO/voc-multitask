"""Train only the P2 specialist on the original 1,258 training IDs. No validation labels read here."""
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, math, time, random
import numpy as np
from PIL import Image,ImageOps
import torch
from settings import WORK,WEIGHT,ROOT,DATA,ids,check_splits,annotation,image_path,area512,digest,write
from predict_one import load_weights
from micro import MicroFCOS,objectives
from checkpoint_id import SHA256

def target_points(boxes,classes,size):
    # A 3x3 centre neighbourhood on the stride-4 grid. The smallest box wins overlaps.
    side=size//4
    wh=boxes[:,2:]-boxes[:,:2]
    choices={}
    for i in np.argsort(wh.prod(1),kind="stable"):
        w,h=wh[i]
        if max(w,h)>148 or w*h>88**2 or min(w,h)<2:continue
        x,y,r,b=boxes[i];cx=(x+r)*.5;cy=(y+b)*.5
        for iy in range(max(0,int(cy/4)-1),min(side,int(cy/4)+2)):
            for ix in range(max(0,int(cx/4)-1),min(side,int(cx/4)+2)):
                X=ix*4+2;Y=iy*4+2
                if x<X<r and y<Y<b and abs(X-cx)<6 and abs(Y-cy)<6:
                    choices.setdefault(iy*side+ix,(int(classes[i])-1,[X-x,Y-y,r-X,b-Y]))
    return choices

class TrainingSet:
    def __init__(self,paste=False):
        check_splits()
        self.ids=ids("train")
        self.gt=[annotation(i) for i in self.ids]
        self.images=[]
        self.priority=[]
        self.cutouts=[]
        for j,(sid,g) in enumerate(zip(self.ids,self.gt)):
            with Image.open(image_path(sid)) as im:
                assert im.size==tuple(reversed(g["shape"]))
                self.images.append(im.convert("RGB"))
            if (area512(g["boxes"],g["shape"])<80**2).any():
                self.priority.append(j)
            if paste:
                with Image.open(DATA/"trainval"/"trainval_segmentations"/(sid+".png")) as im:
                    m=np.asarray(im)
                    for bounds,category in zip(g["boxes"].astype(int),g["labels"]):
                        x,y,r,b=bounds
                        a=m[y:b,x:r]==category
                        if min(a.shape)<20 or a.mean()<.14:continue
                        ys,xs=np.where(a)
                        if np.ptp(xs)<.65*(r-x) or np.ptp(ys)<.65*(b-y):continue
                        self.cutouts.append((j,tuple(bounds),int(category),Image.fromarray(a.astype(np.uint8)*255)))
        if paste:print("training-only cutouts",len(self.cutouts),flush=True)
        print("train",len(self.images),"with small/medium",len(self.priority),flush=True)

    def paste(self,rng,canvas,b,labels):
        boxes=list(b)
        lab=list(labels)
        w,h=canvas.size
        count=rng.randint(2,7)
        pick=rng.choice(self.cutouts)
        for i in range(count):
            if rng.random()<.65:pick=rng.choice(self.cutouts)
            j,bounds,c,a=pick
            width,height=a.size
            scale=min(108/max(a.size),math.exp(rng.uniform(math.log(14),math.log(62)))/math.sqrt(width*height))
            nw,nh=max(5,round(width*scale)),max(5,round(height*scale))
            for attempt in range(10):
                x=rng.randint(1,w-nw-1);y=rng.randint(1,h-nh-1)
                ok=True
                for l,t,r,bot in boxes:
                    overlap=max(0,min(r,x+nw)-max(l,x))*max(0,min(bot,y+nh)-max(t,y))
                    if overlap>.18*min(nw*nh,(r-l)*(bot-t)):
                        ok=False;break
                if ok:break
            if not ok:continue
            img=self.images[j].crop(bounds).resize((nw,nh),Image.Resampling.BILINEAR)
            mask=a.resize((nw,nh),Image.Resampling.BILINEAR)
            if rng.random()<.5:
                img=ImageOps.mirror(img);mask=ImageOps.mirror(mask)
            canvas.paste(img,(x,y),mask)
            boxes.append([x,y,x+nw,y+nh]);lab.append(c)
        return np.asarray(boxes,np.float32).reshape(-1,4),np.asarray(lab,dtype=int)

    def one(self,rng,S,mosaic,main):
        canvas=Image.new("RGB",(S,S))
        xcut=int(rng.uniform(.36,.64)*S); ycut=int(rng.uniform(.36,.64)*S)
        tiles=[(0,0,xcut,ycut),(xcut,0,S,ycut),(0,ycut,xcut,S),(xcut,ycut,S,S)] if mosaic else [(0,0,S,S)]
        boxes=[];labels=[]
        for k,(x0,y0,x1,y1) in enumerate(tiles):
            idx=main if k==0 else (rng.choice(self.priority) if rng.random()<.30 else rng.randrange(len(self.ids)))
            im=self.images[idx];g=self.gt[idx]
            w,h=im.size
            tw,th=x1-x0,y1-y0
            scale=min(tw/w,th/h)*(rng.uniform(.72,1.58) if mosaic else rng.uniform(.72,1.56))
            stretch=rng.uniform(.91,1.1)
            nw,nh=max(1,round(scale*stretch*w)),max(1,round(scale*h/stretch))
            p=im.resize((nw,nh),Image.Resampling.BILINEAR)
            b=g["boxes"].copy()
            b[:,::2]*=nw/w;b[:,1::2]*=nh/h
            if rng.random()<.5:
                p=ImageOps.mirror(p)
                b[:,::2]=nw-b[:,2::-2]
            # Integer translation and clipping to each independently cropped mosaic tile.
            dx=round((tw-nw)*rng.uniform(.1,.9));dy=round((th-nh)*rng.uniform(.1,.9))
            p=p.crop((max(0,-dx),max(0,-dy),min(nw,tw-dx),min(nh,th-dy)))
            canvas.paste(p,(x0+max(0,dx),y0+max(0,dy)))
            b[:,::2]+=x0+dx;b[:,1::2]+=y0+dy
            area=(b[:,2:]-b[:,:2]).prod(1)
            b[:,::2]=b[:,::2].clip(x0,x1);b[:,1::2]=b[:,1::2].clip(y0,y1)
            spans=b[:,2:]-b[:,:2]
            keep=(spans.min(1)>2)&(spans.prod(1)>.38*area)
            boxes.append(b[keep]);labels.append(g["labels"][keep])
        b=np.concatenate(boxes)
        labels=np.concatenate(labels)
        if self.cutouts and rng.random()<.55:
            b,labels=self.paste(rng,canvas,b,labels)
        return np.asarray(canvas),target_points(b,labels,S),int(((b[:,2:]-b[:,:2]).prod(1)<1024).sum())

    def batch(self,seed,main,S,mos):
        rng=random.Random(seed)
        images=[];loc=[];cat=[];target=[];nsmall=0
        for j,idx in enumerate(main):
            if rng.random()<.20:idx=rng.choice(self.priority)
            im,choices,ns=self.one(rng,S,rng.random()<mos,idx)
            nsmall+=ns
            images.append(im)
            for k,(c,reg) in choices.items():
                loc.append(k+j*(S//4)**2);cat.append(c);target.append(reg)
        return (torch.from_numpy(np.stack(images)),torch.tensor(loc,dtype=torch.long),torch.tensor(cat,dtype=torch.long),
                torch.from_numpy(np.asarray(target,dtype=np.float32).reshape(-1,4)),nsmall)

def train(cfg):
    assert torch.cuda.is_available()
    torch.set_num_threads(3);torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed);random.seed(cfg.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda')
    student=load_weights(WEIGHT,device).eval().requires_grad_(False)
    head=MicroFCOS(student.heads.detection).to(device,memory_format=torch.channels_last)
    if cfg.quality:
        torch.nn.init.constant_(head.center.bias,-4.)
    backbone=student.backbone.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg.lr,weight_decay=.01,fused=True)
    data=TrainingSet(cfg.paste)
    out=WORK/cfg.name
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/"history.csv").exists()
    n=sum(p.numel() for p in head.parameters())
    write(out/"train.json",dict(**vars(cfg),parameters=n,tensor_precision="bf16 forward, fp32 loss/update",
          training_images=len(data.ids),train_ids_sha256=digest(ROOT/"train_ids.txt"),base=SHA256,
          torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),frozen="entire E21",loss="focal + 1.5*giou + 0.5*"+("quality" if cfg.quality else "centerness")))
    print("P2 trainable parameters",n,flush=True)
    center=torch.tensor([.485,.456,.406],device=device)
    std=torch.tensor([.229,.224,.225],device=device)
    b=cfg.batch
    steps=math.ceil(len(data.ids)/b)
    total=steps*cfg.epochs
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as workers, (out/"history.csv").open("w",encoding="utf-8",newline="") as log:
        wr=csv.writer(log);wr.writerow(["epoch","loss","focal","giou","center","small_views","points","lr","elapsed"])
        for ep in range(1,cfg.epochs+1):
            order=list(range(len(data.ids)))
            random.Random(cfg.seed+ep).shuffle(order)
            mosaic=.62 if ep<=cfg.epochs*.75 else .33
            running=torch.zeros(3,device=device)
            nsmall,points=0,0
            pending={}
            def submit(j):
                if j<steps:
                    group=order[j*b:(j+1)*b]
                    pending[j]=workers.submit(data.batch,cfg.seed+ep*10000+j,group,cfg.canvas,mosaic)
            for j in range(3):submit(j)
            for j in range(steps):
                pixels,loc,cat,target,ns=pending.pop(j).result()
                submit(j+3)
                nsmall+=ns;points+=len(cat)
                idx=(ep-1)*steps+j
                lr=cfg.lr*min(1.,(idx+5)/120)*(.1+.9*(1+math.cos(math.pi*idx/total))*.5)
                for grp in opt.param_groups:grp["lr"]=lr
                x=pixels.to(device,non_blocking=True).float()/255.
                jitter=torch.rand((len(x),1,1,3),device=device)*.16+.92
                gain=torch.rand((len(x),1,1,1),device=device)*.28+.86
                x=(((x*gain*jitter).clamp(0,1)-center)/std).permute(0,3,1,2)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    with torch.no_grad():feats=backbone(x)
                    output=head(feats)
                losses=objectives(output,loc.to(device),cat.to(device),target.to(device),quality=cfg.quality)
                loss=losses[0]+1.5*losses[1]+.5*losses[2]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                running+=losses.detach()
                if ep==1 and j in [0,19,79]:
                    print(j+1,"/",steps,"loss",round(loss.item(),3),"seconds",round(time.monotonic()-start,1),flush=True)
            a,c,t=(running/steps).tolist()
            line=[ep,a+1.5*c+.5*t,a,c,t,nsmall,points,lr,time.monotonic()-start]
            wr.writerow(line);log.flush()
            print("epoch",ep,"loss",round(line[1],5),"small views",nsmall,"elapsed",round(line[-1],1),flush=True)
            if ep in (1,2,4,6,8,12,16,20,24,cfg.epochs):
                tmp=out/f"micro_{ep:02d}.tmp"
                torch.save({"state":{k:v.detach().cpu() for k,v in head.state_dict().items()},
                         "epoch":ep,"base_sha256":SHA256},tmp)
                tmp.replace(tmp.with_suffix(".pth"))
    write(out/"complete.json",dict(epochs=cfg.epochs,steps=total,elapsed=time.monotonic()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--canvas",type=int,default=384)
    p.add_argument("--lr",type=float,default=0.00015)
    p.add_argument("--name",default="p2_v1")
    p.add_argument("--paste",action="store_true")
    p.add_argument("--quality",action="store_true")
    train(p.parse_args())
