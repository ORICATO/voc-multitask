"""Development only. Context-head weight selection does not use review labels."""
import argparse,time
import torch
from rstudy import *
from prototype import ContextHead
from inference import preprocess
from context_policy import unpack,logits,probe,correct,seg_delta,joint_context
from voc_kd_inputs.voc_heads import ImageGeometry

def cfgs():
    return [dict(mode=mode,gate=gate,mix=mix,bg=bg) for mode in ("soft","linear","vote","margin")
                for gate in ("equal","tag","uncertain") for mix in (.45,1.,1.8) for bg in (0.,1.5)]
def ctx_model(path,device):
    model=ContextHead().to(device)
    model.load_state_dict(torch.load(path,weights_only=True,map_location=device),strict=True)
    return model.eval().requires_grad_(False)
@torch.inference_mode()
def prepare(epochs):
    protocol()
    device=torch.device('cuda')
    student=frozen_plus(device)
    ns=ids('development')
    models={e:ctx_model(WORK/"context"/f"context_{e:02d}.pth",device) for e in epochs}
    t=time.monotonic()
    for i in range(0,len(ns),4):
        names=ns[i:i+4]
        batch=[preprocess(image_path(n),512) for n in names]
        features=student.original.student.backbone(torch.stack([x for x,g in batch]).to(device))
        for k,model in models.items():
            out=model(features)
            for j,(sid,(_,g)) in enumerate(zip(names,batch,strict=True)):
                f=unpack(out,j,g)
                put("ctx"+str(k),sid,aux=probe(f,g),fine=f["fine"].cpu().numpy(),coarse=f["coarse"].cpu().numpy())
        if i%60==0:print("dev features",i,round(time.monotonic()-t,1),flush=True)

@torch.inference_mode()
def run(epochs):
    from cache_raw import setup
    setup()
    device=torch.device('cuda')
    ns,ds,gt=dev_set()
    configs=cfgs()
    matrices=np.zeros((len(epochs),len(configs),len(ns),21,21),dtype=np.int64)
    t=time.monotonic()
    for i,(sid,d) in enumerate(zip(ns,ds)):
        z=torch.as_tensor(bank("semantic",sid)["z"],device=device)
        assert np.array_equal(d['mask'],z.argmax(0).cpu().numpy())
        geo=ImageGeometry.letterbox(tuple(int(k) for k in d["shape"]))
        y=seg_target(sid).astype(np.int32).reshape(-1);ok=y!=255;target=y[ok]*21
        for h,e in enumerate(epochs):
            aux=bank("ctx"+str(e),sid)
            a=logits({"fine":torch.as_tensor(aux["fine"],device=device)},geo)
            weights={k:joint_context(d,a,k) for k in ("equal","tag","uncertain")}
            mode=None;store=[]
            for j,c in enumerate(configs):
                if mode!=c["mode"]:
                    mode=c["mode"];delta=seg_delta(a,mode)
                pred=correct(z,delta,weights[c["gate"]],c["mix"],c["bg"])
                store.append(pred.argmax(0).byte())
                if (j+1)%12==0 or j+1==len(configs):
                    offset=j+1-len(store)
                    for k,v in enumerate(torch.stack(store).cpu().numpy()):
                        matrices[h,offset+k,i]=np.bincount(target+v.reshape(-1)[ok],minlength=441).reshape(21,21)
                    store=[]
        if i%40==0:print("context eval",i,round(time.monotonic()-t,1),flush=True)
    rows=[]
    ref=np.load(WORK/"base_cm.npy")
    for h,e in enumerate(epochs):
        scores=mask_scores(matrices[h].sum(1))[0]
        block=[]
        for j,c in enumerate(configs):
            part=[float(mask_scores(matrices[h,j,x].sum(0))[0]-mask_scores(ref[x].sum(0))[0]) for x in np.array_split(np.arange(len(ns)),4)]
            block.append(dict(epoch=e,**c,miou=scores[j],folds_up=sum(v>0 for v in part),worst=min(part)))
        print(e,max(block,key=lambda r:r["miou"]),flush=True)
        rows+=block
    np.save(WORK/"ctx_matrices.npy",matrices)
    save_csv(ROOT/"context_dev.csv",rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,nargs="+",default=[4,8,12,16,20,24])
    p.add_argument("--skip",action="store_true")
    args=p.parse_args()
    if not args.skip:prepare(args.epochs)
    run(args.epochs)

