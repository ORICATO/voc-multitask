"""Learn box boundaries, quality and class-independent selection from training examples."""
import argparse,csv,time,math,random
import numpy as np
import torch
from settings import WORK,ROOT,read,write,digest
from edges import EdgeNet

def train(a):
    t=time.monotonic()
    torch.manual_seed(42);torch.set_num_threads(3);random.seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda')
    net=EdgeNet().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,fused=True)
    records=[];info=[]
    for group in a.views:
        folder=WORK/("edge_"+group)
        meta=read(folder/"info.json")
        assert meta["train_ids"]==digest(ROOT/"train_ids.txt") and meta["images"]==1258
        info.append(meta)
        records.extend(sorted(folder.glob("shard_*.npz")))
    out=WORK/a.run;out.mkdir(exist_ok=True,parents=True)
    count=sum(x["rows"] for x in info)
    print("edge-data",count,len(records),flush=True)
    arrays={}
    pos=0
    for f in records:
        with np.load(f) as data:
            n=len(data['iou'])
            for k in data.files:
                values=torch.from_numpy(data[k])
                if k not in arrays:arrays[k]=torch.empty((count,*values.shape[1:]),dtype=values.dtype,device=device)
                arrays[k][pos:pos+n].copy_(values)
            pos+=n
    assert pos==count
    x=arrays["features"][arrays["actual"]>0]
    net.mu.copy_(x.mean(0));net.sigma.copy_(x.std(0).clamp(min=.005))
    write(out/"train.json",dict(**vars(a),params=sum(p.numel() for p in net.parameters()),data=info,seed=42,device=torch.cuda.get_device_name()))
    steps=math.ceil(count/a.batch)
    with (out/"history.csv").open("w",encoding='utf-8-sig',newline="") as file:
        wr=csv.writer(file);wr.writerow(["epoch","edge","quality","lr","elapsed"])
        for ep in range(1,a.epochs+1):
            order=torch.randperm(count,device=device)
            accum=torch.zeros(2,device=device)
            for i,ix in enumerate(order.split(a.batch)):
                at=(ep-1)*steps+i
                lr=a.lr*min(1.,(at+8)/120)*(.1+.9*(1+math.cos(math.pi*at/(steps*a.epochs)))*.5)
                for grp in opt.param_groups:grp["lr"]=lr
                opt.zero_grad(set_to_none=True)
                inp=[arrays[k][ix] for k in ["patch","features","delta","iou","actual"]]
                if a.erase:
                    # Occasional semantic corruption trains fallback to the original boundary.
                    keep=torch.rand(len(ix),device=device)>.10
                    inp[0][:,:4]*=keep[:,None,None,None]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    edge,quality=net.loss(*inp)
                loss=edge+2.*quality
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                accum+=torch.stack([edge,quality]).detach()*len(ix)
            e,q=(accum/count).tolist()
            elapsed=round(time.monotonic()-t,1)
            wr.writerow([ep,e,q,lr,elapsed]);file.flush()
            print(ep,round(e,4),round(q,4),elapsed,flush=True)
            if ep in [1,2,4,8,12,16,24,a.epochs]:
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/f"edge_{ep:02d}.pth")
    write(out/'complete.json',dict(epochs=ep,steps=steps*ep,seconds=elapsed,peak_cuda=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--views",nargs="+",default=["train","jitter"],choices=["train","jitter"])
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--run",default="edge")
    p.add_argument("--batch",type=int,default=160)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--erase",action="store_true")
    train(p.parse_args())

