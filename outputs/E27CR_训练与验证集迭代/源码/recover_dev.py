"""Dev-only factorial comparison of shared evidence rules."""
import torch,time,json
from rstudy import *
from prototype import ContextHead
from context_policy import logits
from recovery import confidence,cues,fuse
from reconcile import reduce_dense
from voc_kd_inputs.voc_heads import ImageGeometry
from cache_raw import setup

def policies():
    yield {}
    for mode in ("standard","soft","calm","trust","positive"):
        for mix in (.45,1.0,1.6):
            yield {mode:mix}
    for mode in ("spatial","consensus","alt","recall","weak","sparse","mask"):
        for factor in ([2.,4.,6.] if mode in ["spatial","recall","mask"] else [5.,10.,15.]):
            for core in ({"standard":.45},{"calm":1.0},{"trust":1.0}):
                yield {**core,mode:factor}
    for bg in [-1.,1.,2.,3.]:
        for op in ("standard","soft","calm","trust"):
            yield {op:1.,'bg':bg}

@torch.inference_mode()
def run():
    setup()
    device="cuda";ns,ds,gt=dev_set()
    options=list(policies())
    pairs=[(12,20),(16,24),(24,20),(24,24)]
    mats=np.zeros((len(pairs),len(options),len(ns),21,21),np.int64)
    t=time.monotonic()
    for i,(sid,ref) in enumerate(zip(ns,ds)):
        z=torch.as_tensor(bank("semantic",sid)["z"],device=device)
        geo=ImageGeometry.letterbox(tuple(int(k) for k in ref['shape']))
        y=seg_target(sid).astype(np.int32).reshape(-1);ok=y!=255;target=y[ok]*21
        for h,(de,ce) in enumerate(pairs):
            dense=reduce_dense(bank("dense"+str(de),sid))
            alt=bank("ctx"+str(ce),sid)
            a=logits({"fine":torch.as_tensor(alt["fine"],device=device)},geo)
            weights=confidence(dense,alt["aux"],ref,z,ref["shape"])
            signals=cues(z,a,weights)
            store=[]
            for j,cfg in enumerate(options):
                store.append(fuse(z,signals,cfg).argmax(0).byte())
                if (j+1)%12==0 or j+1==len(options):
                    offset=j+1-len(store)
                    for k,v in enumerate(torch.stack(store).cpu().numpy()):
                        mats[h,offset+k,i]=np.bincount(target+v.reshape(-1)[ok],minlength=441).reshape(21,21)
                    store=[]
            del signals,weights
        if i%50==0:print("dev pixel correction",i,round(time.monotonic()-t,1),flush=True)
    ref=np.load(WORK/"base_cm.npy")
    rows=[]
    for h,(de,ce) in enumerate(pairs):
        assert np.array_equal(mats[h,0],ref)
        scores=mask_scores(mats[h].sum(1))[0]
        block=[]
        for j,c in enumerate(options):
            part=[float(mask_scores(mats[h,j,x].sum(0))[0]-mask_scores(ref[x].sum(0))[0]) for x in np.array_split(np.arange(len(ns)),4)]
            block.append(dict(det=de,context=ce,cfg=json.dumps(c),miou=scores[j],folds_up=sum(v>0 for v in part),worst=min(part)))
        print(de,ce,max(block,key=lambda r:r["miou"]),max(block,key=lambda r:r["miou"]+.3*r["worst"]),flush=True)
        rows+=block
    np.save(WORK/"recover_matrix.npy",mats)
    save_csv(ROOT/"recovery_dev.csv",rows)
if __name__=="__main__":run()

