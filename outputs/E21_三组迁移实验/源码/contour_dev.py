from rstudy import *
from contour import context_vote,map_bank,corrected
from focus import render
from cache_raw import setup
from context_policy import logits
from voc_kd_inputs.voc_heads import ImageGeometry
import torch,time
def variants():
    for kind in ("raw","protected","positive","selective","confirmed","independent","strict","interior"):
        for w in (3.,6.,10.):
            for mix in (0.,.45):
                for b in (0.,.5,1.0):
                    yield dict(kind=kind,weight=w,vote=mix,bias=b)
@torch.inference_mode()
def run():
    setup();device="cuda"
    ns,refs,gt=dev_set()
    options=list(variants())
    t=time.monotonic()
    mats=np.zeros((len(options),len(ns),21,21),np.int64)
    for i,(sid,ref) in enumerate(zip(ns,refs)):
        z=torch.as_tensor(bank("semantic",sid)["z"],device=device)
        geo=ImageGeometry.letterbox(tuple(int(k) for k in ref['shape']))
        y=seg_target(sid).astype(np.int32).reshape(-1);ok=y!=255;target=y[ok]*21
        alt=logits({"fine":torch.as_tensor(bank("ctx20",sid)["fine"],device=device)},geo)
        aux=context_vote(alt,ref)
        fields=map_bank(z,render(bank("focus20",sid),z),alt)
        store=[]
        for j,cfg in enumerate(options):
            store.append(corrected(z,fields[cfg["kind"]],aux,cfg).argmax(0).byte())
            if (j+1)%12==0 or j+1==len(options):
                offset=j+1-len(store)
                for k,v in enumerate(torch.stack(store).cpu().numpy()):
                    mats[offset+k,i]=np.bincount(target+v.reshape(-1)[ok],minlength=441).reshape(21,21)
                store=[]
        del fields
        if i%50==0:print("dev",i,round(time.monotonic()-t,1),flush=True)
    ref=np.load(WORK/"base_cm.npy")
    scores=mask_scores(mats.sum(1))[0]
    rows=[]
    for j,c in enumerate(options):
        part=[float(mask_scores(mats[j,x].sum(0))[0]-mask_scores(ref[x].sum(0))[0]) for x in np.array_split(np.arange(len(ns)),4)]
        rows.append(dict(**c,miou=scores[j],folds_up=sum(v>0 for v in part),worst=min(part),**{f'part{i}':v for i,v in enumerate(part)}))
    print("best overall",max(rows,key=lambda r:r["miou"]))
    for s in sorted([r for r in rows if r['folds_up']==4],key=lambda r:-r["miou"])[:5]:print(s)
    np.save(WORK/"contour.npy",mats)
    save_csv(ROOT/"contour_dev.csv",rows)
if __name__=="__main__":run()

