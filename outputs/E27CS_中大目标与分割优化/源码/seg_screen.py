"""Compare box support, evidence priors and colour-supported smoothing on development only."""
import argparse,time,json
import numpy as np
import torch
from PIL import Image
from settings import ROOT,WORK,ids,image_path,plan,annotation,read,write
from protocol import seg_target,get,mask_scores,save_csv
from semantic_prior import build_prior
from spatial_evidence import spatial_map,change_logits
from voc_kd_inputs.overall_rules import prepare
from voc_kd_inputs.voc_heads import ImageGeometry
from fusion import decode
from logit_calibration import segment_logits
from cache_raw import setup
from semantics import Maps

def restored(d,device,p):
    geo=ImageGeometry.letterbox(tuple(int(k) for k in d["shape"]))
    det=decode({k:d["pool_"+k] for k in ("boxes","labels","scores","level")})
    det.update(class_probabilities=d["image"],mask=d["native"])
    ctx=prepare({k:torch.as_tensor(v,device=device) for k,v in det.items()},torch.as_tensor(d["logits"],device=device),geo)
    z=segment_logits(ctx,p['segmentation'])
    sm=spatial_map(torch.as_tensor(d["cam"],device=device),geo)
    return change_logits(z,sm,d['class_probabilities'],p["classification"]["thresholds"],p["spatial"])

def basic():
    cfg=[{}]
    for k in ("global","prior","absence","flag","presence","support","inside","outside","adaptive","smooth","guide","edge","coherence","local"):
        scales={
            "global":(-1,1,2),
            "adaptive":(1,2,4,7,10),
            "prior":(-1,.5,1,2,4),
            "flag":(-1,.5,1,2),
            "absence":(-1.,1.,2.,4.),
            "support":(-1.,1.,2.,4.,6.),
            "inside":(1.,2.,4.,6.),
            "presence":(1.,2.,4.),
            "outside":(1.,2.,4.),
            "smooth":(1.,3.,5.),
            "guide":(2.,4.,7.),
            "edge":(2.,4.,7.)}.get(k,(.5,1.,2.))
        for x in scales:cfg.append({k:x})
    return cfg

@torch.inference_mode()
def run(name,cfg):
    setup()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p=plan()
    n=ids("development")
    t=time.monotonic()
    matrices=np.zeros((len(cfg),len(n),21,21),np.int64)
    changed=0
    for i,sid in enumerate(n):
        d=get(sid)
        z=restored(d,device,p)
        changed+=int((z.argmax(0).cpu().numpy()!=d["mask"]).sum())
        rgb=None
        if any('guide' in spec or 'edge' in spec for spec in cfg):
            with Image.open(image_path(sid)) as src:
                rgb=torch.as_tensor(np.array(src.convert('RGB')),device=device).float().permute(2,0,1)/255.
        maps=Maps(d,z,rgb)
        y=torch.as_tensor(seg_target(sid),device=device,dtype=torch.long)
        # Accumulate multi-configuration pixel confusion counts via CPU bincount on compact masks.
        gt=y.cpu().numpy().reshape(-1);valid=gt!=255;target=gt[valid]*21
        for j in range(0,len(cfg),16):
            preds=torch.stack([maps.predict(spec).byte() for spec in cfg[j:j+16]]).cpu().numpy()
            for k,pr in enumerate(preds):
                matrices[j+k,i]=np.bincount(target+pr.reshape(-1)[valid],minlength=441).reshape(21,21)
        if i%50==0:print(name,i,'/',len(n),round(time.monotonic()-t,1),'s',flush=True)
        del maps
    print("S mismatched pixels:",changed)
    assert changed==0
    miou,cat=mask_scores(matrices.sum(1))
    assert abs(miou[0]-read(WORK/"ref_dev.json")["miou"])<1e-10
    rows=[]
    for j,spec in enumerate(cfg):
        valid=np.array_split(np.arange(len(n)),4)
        folds=[float(mask_scores(matrices[j,x].sum(0))[0]-mask_scores(matrices[0,x].sum(0))[0]) for x in valid]
        rows.append(dict(config=json.dumps(spec,sort_keys=True),miou=miou[j],delta_pp=100*(miou[j]-miou[0]),
                         partitions_up=int(np.sum(np.array(folds)>0)),**{f'part_{i+1}':v for i,v in enumerate(folds)}))
    save_csv(ROOT/(name+"_dev.csv"),rows)
    np.save(WORK/(name+".npy"),matrices)
    for row in sorted(rows,key=lambda x:-x['miou'])[:16]:
        print(row["config"],round(row["miou"],6),row["partitions_up"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--configs")
    p.add_argument("--name",default="seg")
    a=p.parse_args()
    run(a.name,read(ROOT/a.configs) if a.configs else basic())
