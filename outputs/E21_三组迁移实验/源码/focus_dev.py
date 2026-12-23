"""Evaluate region-only mask evidence. Candidate policies operate globally, using no image-specific settings."""
import argparse,torch,time,csv
from rstudy import *
from focus import focus_predict,FocusHead,render
from reconcile import reduce_dense
from inference import preprocess
from context_policy import logits
from voc_kd_inputs.voc_heads import ImageGeometry
from cache_raw import setup

def load_focus(p,device):
    model=FocusHead()
    model.load_state_dict(torch.load(p,weights_only=True,map_location=device),strict=True)
    return model.to(device).eval().requires_grad_(False)
def cache(epochs):
    ns,refs,gt=dev_set()
    device=torch.device('cuda')
    student=frozen_plus(device)
    heads={e:load_focus(WORK/"focus"/f"focus_{e:02d}.pth",device) for e in epochs}
    t=time.monotonic()
    for i in range(0,len(ns),4):
        chunk=ns[i:i+4]
        batch=[preprocess(image_path(j),512) for j in chunk]
        feats=student.original.student.backbone(torch.stack([x[0] for x in batch]).to(device))
        geos=[g for _,g in batch]
        ds=[reduce_dense(bank("dense"+str(read(ROOT/"detector.json")["epoch"]),n)) for n in chunk]
        for e,net in heads.items():
            results=focus_predict(net,feats,refs[i:i+4],ds,geos)
            for sid,d in zip(chunk,results,strict=True):put("focus"+str(e),sid,**d)
        if i%60==0:print("dev crop masks",i,round(time.monotonic()-t,1),flush=True)

def policies():
    yield dict(boost=0.,penalty=0.,use="none",bg=0.,ctx=0.)
    for weight in [1.5,4.,8.,12.]:
        for negative in [0.,.5,1.]:
            for ctx in (0.,.45):
                yield dict(boost=weight,penalty=weight*negative,use="none",bg=0.,ctx=ctx)
    for weight in [3.,7.,12.]:
        for policy in ["weak","activate","background"]:
            for bg in [0.,1.]:
                yield dict(boost=weight,penalty=weight*.35,use=policy,bg=bg,ctx=.45)

def combine(z,ref,fields,ctx_map,spec):
    plus,minus,cover=fields
    score=torch.as_tensor(ref['class_probabilities'],dtype=z.dtype,device=z.device)[:,None,None]
    bonus=spec["boost"]*plus
    if spec["use"]=="weak":bonus=bonus*(1.-score*.8)
    if spec["use"]=="activate":bonus=bonus*(1.-score)**.5
    if spec["use"]=="background":bonus=bonus*(.15+.85*torch.sigmoid((z[0:1]-z[1:])/2.))
    out=z.clone()
    out[1:]+=bonus-spec["penalty"]*minus
    if spec["ctx"]:out[1:]+=ctx_map*spec["ctx"]
    if spec['bg']:out[0]+=spec["bg"]
    return out

@torch.inference_mode()
def run(epochs,skip=False):
    if not skip:cache(epochs)
    setup();device="cuda"
    ns,refs,gt=dev_set()
    options=list(policies())
    t=time.monotonic()
    mats=np.zeros((len(epochs),len(options),len(ns),21,21),np.int64)
    for i,(sid,ref) in enumerate(zip(ns,refs)):
        z=torch.as_tensor(bank("semantic",sid)["z"],device=device)
        geo=ImageGeometry.letterbox(tuple(int(k) for k in ref['shape']))
        y=seg_target(sid).astype(np.int32).reshape(-1);ok=y!=255;target=y[ok]*21
        alt=bank("ctx20",sid)
        a=logits({"fine":torch.as_tensor(alt["fine"],device=device)},geo)
        q=(a/2).softmax(0)
        weight=torch.as_tensor(ref["class_probabilities"],dtype=z.dtype,device=z.device)[:,None,None]
        ctx_map=5*(q[1:]-q[:1])*(.35+.65*weight)
        for h,e in enumerate(epochs):
            fields=render(bank("focus"+str(e),sid),z)
            store=[]
            for j,cfg in enumerate(options):
                store.append(combine(z,ref,fields,ctx_map,cfg).argmax(0).byte())
                if (j+1)%12==0 or j+1==len(options):
                    offset=j+1-len(store)
                    for k,v in enumerate(torch.stack(store).cpu().numpy()):
                        mats[h,offset+k,i]=np.bincount(target+v.reshape(-1)[ok],minlength=441).reshape(21,21)
                    store=[]
            del fields
        if i%40==0:print("eval",i,round(time.monotonic()-t,1),flush=True)
    ref=np.load(WORK/"base_cm.npy")
    rows=[]
    for h,e in enumerate(epochs):
        assert np.array_equal(mats[h,0],ref)
        scores=mask_scores(mats[h].sum(1))[0]
        block=[]
        for j,c in enumerate(options):
            part=[float(mask_scores(mats[h,j,x].sum(0))[0]-mask_scores(ref[x].sum(0))[0]) for x in np.array_split(np.arange(len(ns)),4)]
            block.append(dict(epoch=e,**c,miou=scores[j],folds_up=sum(v>0 for v in part),worst=min(part)))
        print(e,max(block,key=lambda r:r["miou"]),max(block,key=lambda r:r["miou"]+.3*r["worst"]),flush=True)
        rows+=block
    np.save(WORK/"focus_grid.npy",mats)
    save_csv(ROOT/"focus_dev.csv",rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,nargs="+",default=[4,8,12,16,20])
    p.add_argument("--skip",action="store_true")
    a=p.parse_args()
    run(a.epochs,a.skip)

