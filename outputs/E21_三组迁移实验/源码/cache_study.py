"""Cache predictions without reading the matching labels. Optional heads share one backbone call."""
import argparse,time,hashlib
import numpy as np
import torch
from cache_raw import setup,extract
from inference import preprocess,postprocess,cam_logits,local_evidence
from predict_one import load_weights
from settings import WORK,WEIGHT,ids,check_splits,image_path,plan,write,digest
from proposals import micro_head,proposals,projected

def hashed(record,keys):
    h=hashlib.sha256()
    for key in keys:
        d=np.ascontiguousarray(record[key])
        h.update(str((d.dtype,d.shape)).encode());h.update(d.tobytes())
    return h.hexdigest()

def one_batch(model,batch):
    x,geos=zip(*batch,strict=True)
    device=next(model.parameters()).device
    features=model.backbone(torch.stack(x).to(device))
    outputs=model.heads(features,geos)
    maps=cam_logits(model.heads.classification,features[-1])
    raw=[]
    for i,geo in enumerate(geos):
        r=extract(outputs,i,geo)
        r["local"]=local_evidence(model.heads.classification,features[-1][i],geo)
        r["class_map"]=maps[i]
        raw.append(r)
    return features,geos,raw

def write_proposals(name,images,rows):
    folder=WORK/"pool"/name
    folder.mkdir(parents=True,exist_ok=True)
    for sid,det in zip(images,rows,strict=True):
        np.savez(folder/(sid+".npz"),**det)

@torch.inference_mode()
def run(args):
    check_splits()
    val=ids("development")
    setup()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_weights(WEIGHT,device).eval()
    heads={f"{args.run}_{e:02d}":micro_head(model,WORK/args.run/f"micro_{e:02d}.pth") for e in args.epochs}
    p=plan()
    start=time.monotonic()
    summaries={}
    seen=[]
    hook=model.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    for i in range(0,len(val),4):
        names=val[i:i+4]
        batch=[preprocess(image_path(x),512) for x in names]
        features,geos,raw=one_batch(model,batch)
        if not args.only_aux:
            base=postprocess(raw,{"C":p},{},device)["C"]["joint"]
            for name,r,d in zip(names,raw,base,strict=True):
                summaries[name]=[hashed(d,("boxes","labels","scores")),hashed(d,("mask",))]
                write_proposals("ref",[name],[dict(boxes=d["boxes"],labels=d["labels"],scores=d["scores"],p=r["p"],
                    confidence=d["class_probabilities"],present=d["class_present"],mask=r["mask"],shape=r["shape"])])
                q={k:r[k] for k in ("labels","boxes","scores","level")}
                write_proposals("raw",[name],[q])
            for f in (2,3):
                write_proposals("up"+str(f),names,proposals(projected(model.heads.detection,features,f),geos))
        for key,head in heads.items():
            write_proposals(key,names,proposals(head(features),geos))
        if (i%64==0 or i+len(names)==157):print(i+len(names),"/157",round(time.monotonic()-start,1),flush=True)
    hook.remove()
    assert sum(seen)==157 and len(seen)==40
    if not args.only_aux:write(WORK/"ref_hash.json",summaries)
    write(WORK/(args.run+"_cache.json"),{"epochs":args.epochs,"batches":len(seen),"n":sum(seen),
              "digests":{str(k):digest(WORK/args.run/f"micro_{k:02d}.pth") for k in args.epochs}})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="p2_v1")
    p.add_argument("--epochs",type=int,nargs="*",default=[2,4,8,12,16])
    p.add_argument("--only-aux",action="store_true")
    run(p.parse_args())

