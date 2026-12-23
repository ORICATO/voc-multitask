"""Dev checks of bounded auxiliary evidence, box support and smoothing."""
from settings import WORK,ROOT,ids,read,write,image_path,plan
from protocol import get,save_csv,mask_scores,seg_target
from pixel import PixelHead
from semantics import Maps
from seg_screen import restored
from study import base_net,preprocess
from mask_mix import rgb_input,compose
from voc_kd_inputs.overall_rules import _restored
import torch,numpy as np,json,time

def options():
    # Compare each incremental step; common policies only.
    groups=[{},dict(edge=2.),dict(edge=2.,softout=1.5),dict(edge=2.,softout=1.5,faint=2.,prior=-1.)]
    for g in groups:
        yield dict(maps=g,amount=0.,bg=0.,gating="plain",cap=5.)
        for amount in [.35,.65,1.0,1.4]:
            yield dict(maps=g,amount=amount,bg=0.,gating="plain",cap=5.)
    for g in groups[-2:]:
        for cap in [3.,5.,8.]:
            for amount in [.65,1.,1.4]:
                for gate in ["plain","confident","concordant","uncertain"]:
                    yield dict(maps=g,amount=amount,bg=0.,gating=gate,cap=cap)
        for bg in [-1.,-.5,.5,1.]:
            for amount in [.65,1.]:
                yield dict(maps=g,amount=amount,bg=bg,gating="plain",cap=5.)

@torch.inference_mode()
def run():
    device=torch.device("cuda")
    s=base_net(device);cfg=plan()
    head=PixelHead().to(device).eval()
    head.load_state_dict(torch.load(WORK/"pixel"/"pixel_20.pth",map_location=device,weights_only=True))
    names=ids("development")
    t=time.monotonic()
    configs=[]
    for spec in options():
        if spec not in configs:configs.append(spec)
    matrices=np.zeros((len(configs),len(names),21,21),dtype=np.int64)
    for i in range(0,len(names),4):
        chunk=names[i:i+4]
        batch=[preprocess(image_path(j),512) for j in chunk]
        feats=s.student.backbone(torch.stack([x[0] for x in batch]).to(device))
        aux=head(feats)[0]
        for j,sid in enumerate(chunk):
            d=get(sid)
            z=restored(d,device,cfg)
            assert np.array_equal(d['mask'],z.argmax(0).cpu().numpy())
            rgb=rgb_input(batch[j]).to(device)
            maps=Maps(d,z,rgb)
            logits=_restored(aux[j],batch[j][1])
            delta=logits[1:]-logits[:1]
            conf=torch.as_tensor(d["class_probabilities"],dtype=z.dtype,device=device)
            bases={};saturate={cap:(delta/cap).tanh()*cap for cap in [3.,5.,8.]}
            gt=seg_target(sid).astype(np.int32).reshape(-1); valid=gt!=255;target=gt[valid]*21
            for off in range(0,len(configs),16):
                preds=[]
                for spec in configs[off:off+16]:
                    key=str(spec["maps"])
                    if key not in bases:
                        corrected=z.clone()
                        for n,w in spec["maps"].items():corrected[1:].add_(maps.feature(n),alpha=w)
                        bases[key]=corrected
                    pred=compose(bases[key],saturate[spec["cap"]],spec["amount"],spec["bg"],spec["gating"],conf)
                    preds.append(pred.argmax(0).byte())
                for row,pred in enumerate(torch.stack(preds).cpu().numpy()):
                    matrices[off+row,i+j]=np.bincount(target+pred.reshape(-1)[valid],minlength=441).reshape(21,21)
            del maps,bases,saturate
        if i%60==0:print("dev decoder",i,round(time.monotonic()-t,1),flush=True)
    stats=[]
    mean=mask_scores(matrices.sum(1))[0]
    for j,spec in enumerate(configs):
        parts=[float(mask_scores(matrices[j,x].sum(0))[0]-mask_scores(matrices[0,x].sum(0))[0]) for x in np.array_split(np.arange(len(names)),4)]
        stats.append(dict(config=json.dumps(spec),miou=mean[j],delta_pp=100*(mean[j]-mean[0]),
                          folds_better=sum(p>0 for p in parts),worst=min(parts),**{f'part{i}':v for i,v in enumerate(parts)}))
    print("best overall",max(stats,key=lambda r:r["miou"]))
    for s in sorted([r for r in stats if r['folds_better']==4],key=lambda r:-r["miou"])[:5]:print(s)
    save_csv(ROOT/"mask_dev.csv",stats);np.save(WORK/"mask_grid.npy",matrices)

if __name__=="__main__":run()

