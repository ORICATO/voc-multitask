"""Dev-only study of an additional decoder. All images pass through the backbone once."""
import time,torch,numpy as np
from settings import WORK,ROOT,ids,read,write,image_path
from protocol import get,save_csv,mask_scores,seg_target
from pixel import PixelHead
from semantics import Maps
from seg_screen import restored,plan
from study import base_net,preprocess
from voc_kd_inputs.overall_rules import _restored

def fuse(primary,aux,method,weight,bg):
    delta=aux[1:]-aux[:1]
    if method=="soft":
        adj=(delta/5.).tanh()*5.
    elif method=="contrast":
        probs=(aux/2.).softmax(0)
        adj=5*(probs[1:]-probs[:1])
    else:adj=delta
    result=primary.clone()
    result[1:].add_(adj,alpha=weight)
    result[0]+=bg*weight
    return result

def options():
    yield ("plain",0.,0.)
    yield ("aux",1.,0.)
    for weight in (.15,.35,.65,1.):
        for kind in ("logit","soft","contrast"):
            for bg in (0.,1.5,3.):
                yield (kind,weight,bg)

@torch.inference_mode()
def run():
    device=torch.device("cuda")
    s=base_net(device)
    cfg=plan()
    epochs=[4,8,12,16,20]
    heads={}
    for e in epochs:
        net=PixelHead().to(device).eval()
        net.load_state_dict(torch.load(WORK/"pixel"/f"pixel_{e:02d}.pth",map_location=device,weights_only=True))
        heads[e]=net
    names=ids("development")
    t=time.monotonic()
    options0=list(options())
    combinations=[(k,method,w,bg) for k in ("plain","guided") for method,w,bg in options0]
    matrices=np.zeros((len(epochs),len(combinations),len(names),21,21),dtype=np.int64)
    for i in range(0,len(names),4):
        chunk=names[i:i+4]
        batch=[preprocess(image_path(j),512) for j in chunk]
        feats=s.student.backbone(torch.stack([x[0] for x in batch]).to(device))
        aux=[h(feats)[0] for h in heads.values()]
        for j,sid in enumerate(chunk):
            d=get(sid)
            z=restored(d,device,cfg)
            assert np.array_equal(d['mask'],z.argmax(0).cpu().numpy())
            x,g=batch[j]
            left,top=g.pad_xy;h,w=g.resized_size
            rgb=x.to(device)*torch.tensor([.229,.224,.225],device=device)[:,None,None]+torch.tensor([.485,.456,.406],device=device)[:,None,None]
            maps=Maps(d,z,rgb[:,top:top+h,left:left+w])
            corrected=z.clone()
            for key,weight in {"edge":2.,"softout":1.5,"faint":2.,"prior":-1.}.items():
                corrected[1:].add_(maps.feature(key),alpha=weight)
            gt=seg_target(sid).astype(np.int32).reshape(-1); valid=gt!=255;target=gt[valid]*21
            for k,raw in enumerate(aux):
                s2=_restored(raw[j],g)
                for off in range(0,len(combinations),16):
                    preds=[]
                    for fix,method,amount,bg in combinations[off:off+16]:
                        core=z if fix=="plain" else corrected
                        mask=(s2 if method=="aux" else fuse(core,s2,method,amount,bg)).argmax(0).byte()
                        preds.append(mask)
                    data=torch.stack(preds).cpu().numpy()
                    for row,pred in enumerate(data):
                        matrices[k,off+row,i+j]=np.bincount(target+pred.reshape(-1)[valid],minlength=441).reshape(21,21)
            del maps
        if i%40==0:print("dev segmentation",i,round(time.monotonic()-t,1),flush=True)
    stats=[]
    for k,e in enumerate(epochs):
        mean=mask_scores(matrices[k].sum(1))[0]
        for j,(step,method,amount,bg) in enumerate(combinations):
            parts=[float(mask_scores(matrices[k,j,part].sum(0))[0]-mask_scores(matrices[k,0,part].sum(0))[0]) for part in np.array_split(np.arange(len(names)),4)]
            stats.append(dict(epoch=e,prep=step,mode=method,weight=amount,bg=bg,miou=mean[j],delta_pp=100*(mean[j]-mean[0]),
                      folds_better=sum(p>0 for p in parts),worst=min(parts)))
        print(e,"aux",mean[1],"guided",mean[len(options0)],"best",mean.max(),combinations[mean.argmax()])
    save_csv(ROOT/"pixel_dev.csv",stats)
    np.save(WORK/"pixel_grid.npy",matrices)

if __name__=="__main__":run()

