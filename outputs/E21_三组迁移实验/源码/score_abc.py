"""Aggregate evaluation and integrity checks for a fixed subset of the original 315 images."""
from collections import Counter
import time,hashlib
import numpy as np
from settings import ROOT,WORK,ids,image_path,annotation,area512,digest,read,write,original_policy,ZH
from protocol import dsummary,foreground,seg_target,confusion,save_csv,mask_scores,average_f1,ap_for_boxes
from voc_kd_inputs.metrics import macro_f1
from val_metrics import match_one_image

FIELDS=("boxes","scores","labels","class_present","class_probabilities","mask")
DET=FIELDS[:3]
def fingerprint(p):
    h=hashlib.sha256()
    for key in FIELDS:
        a=np.ascontiguousarray(p[key])
        h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()
def validate(x,g):
    assert len(x["boxes"])==len(x["labels"])==len(x["scores"])<=100
    assert x["mask"].shape==g["shape"] and x["mask"].max()<=20
    assert x["class_present"].shape==x["class_probabilities"].shape==(20,)
    assert all(np.isfinite(x[k]).all() for k in FIELDS)
    assert ((x["labels"]>=1)&(x["labels"]<=20)).all() and (x["boxes"][:,2:]>x["boxes"][:,:2]).all()
    assert ((x["scores"]>=0)&(x["scores"]<=1.)).all()
def subset_metrics(pred,cm,present,labels,truth,ix):
    ds=[pred[i] for i in ix];gt=[truth[i] for i in ix]
    m=dsummary(ds,gt,True)
    y=labels[ix];p=present[ix]
    f=macro_f1(p,y)
    assert abs(f-average_f1(p,y).mean())<1.e-10
    iou,_=mask_scores(cm[ix].sum(0))
    m.update(macro_f1=f,mIoU=iou,mean=(f+iou+m['AP50'])/3,integer_mean=(f+iou+m['integer_AP50'])/3,
             cls_fp=int(((y==-1)&p).sum()),cls_fn=int(((y==1)&~p).sum()))
    return m
def outrow(k,m):
    print(k,"%.4f / %.4f / %.4f / %.4f / %.4f"%tuple(100*m[f] for f in ('macro_f1','AP50','AP75','mIoU','mean')),m['sHit50'],m["hit50"],m['tp50'],m['fp50'],flush=True)
def detach(items):
    return [{k:p[k] for k in DET} for p in items]

def accumulate(part,methods,folder,*,store=False):
    import torch
    from inference import preprocess
    import cache_raw
    assert part in ('development','validation')
    names=ids(part)
    if part=='validation':
        from final_lock import verify
        verify()
    y=foreground(names)
    truth=[annotation(n) for n in names]
    folder.mkdir(exist_ok=True,parents=True)
    data={};cms={};tags={};probs={};hashes={};calls=[];t=time.monotonic()
    def observe(m,x,y):calls.append(len(x[0]))
    for off in range(0,len(names),4):
        chunk=names[off:off+4]
        batch=[preprocess(image_path(j),512) for j in chunk]
        gt_masks=[seg_target(i) for i in chunk]
        for backbone,fn in methods:
            prior=len(calls)
            hook=backbone.register_forward_hook(observe)
            try:
                with torch.inference_mode():pred=fn(batch)
            finally:hook.remove()
            assert calls[prior:]==[len(chunk)]
            for k,items in pred.items():
                assert len(items)==len(chunk)
                if k not in data:
                    data[k]=[];cms[k]=[];tags[k]=[];probs[k]=[];hashes[k]=[]
                assert len(data[k])==off
                for j,p in enumerate(items):
                    validate(p,truth[off+j])
                    hashes[k].append(fingerprint(p))
                    cms[k].append(confusion(p["mask"],gt_masks[j]))
                    tags[k].append(p["class_present"].copy())
                    probs[k].append(p["class_probabilities"].copy())
                    if store:
                        from PIL import Image
                        for path in [folder/"masks"/k]:
                            path.mkdir(exist_ok=True,parents=True)
                            Image.fromarray(p['mask']).save(path/(chunk[j]+'.png'))
                data[k].extend(detach(items))
        if off%64==0 or off+4>=len(names):
            print(part,off+len(batch),"/",len(names),round(time.monotonic()-t,1),"s",flush=True)
    report={};categories=[]
    print("F1 / AP50 / AP75 / IoU / mean / small hits / all hits / TP50 / FP50")
    for k,ls in data.items():
        p=np.stack(tags[k]);mat=np.stack(cms[k])
        report[k]={}
        for partname in (["development","review","validation"] if part=="validation" else [part]):
            wanted=set(ids(partname));ix=[j for j,n in enumerate(names) if n in wanted]
            assert len(ix)==len(wanted)
            m=subset_metrics(ls,mat,p,y,truth,ix)
            report[k][partname]=m
            if partname==part:outrow(k,m)
        f1=average_f1(p,y)
        a=ap_for_boxes(ls,truth);b=ap_for_boxes(ls,truth,threshold=.75);u=mask_scores(mat.sum(0))[1]
        for j,c in enumerate(ZH):
            categories.append(dict(model=k,category=c,F1=f1[j],AP50=a[j],AP75=b[j],IoU=u[j+1]))
        categories.append(dict(model=k,category="背景",IoU=u[0]))
        if store:
            np.savez_compressed(folder/(k+".npz"),ids=names,classification=p,probabilities=np.stack(probs[k]),cm=mat,
                  counts=[len(d["boxes"]) for d in ls],**{a:np.concatenate([d[a] for d in ls]) for a in DET})
    assert sum(calls)==len(methods)*len(names)
    save_csv(folder/'by_class.csv',categories)
    save_csv(folder/'image_hashes.csv',[dict(image_id=name,**{k:v[j] for k,v in hashes.items()}) for j,name in enumerate(names)])
    result=dict(scores=report,subset=part,n=len(names),batches=len(calls),n_forward_groups=len(methods),single_backbone_verified=True,
                seconds=time.monotonic()-t,ids_hash=digest(ROOT/(part+"_ids.txt")))
    write(folder/"scores.json",result)
    return report,hashes

def fixed_methods(net):
    from abc_model import base_compare,unified
    raw=net.plus.original.student
    p=original_policy()
    return [(raw.backbone,lambda b:base_compare(raw,b,{"A_shared":unified(p),"A":p})),
            (raw.backbone,lambda b:{"B_S":net.plus.original(b)}),
            (raw.backbone,lambda b:{"B_Plus":net.plus(b,"S+")}),
            (raw.backbone,lambda b:{"B":net(b,"R")})]

if __name__=="__main__":
    from rstudy import protocol
    from abc_model import transfer,parameters
    protocol()
    net=transfer("cuda")
    assert not any(p.requires_grad for p in net.parameters())
    print(parameters(net),flush=True)
    rep,hashes=accumulate("development",fixed_methods(net),ROOT/"开发"/"AB")
    for k in ['B_S','B_Plus','B']:
        assert rep[k]["development"]["macro_f1"]==rep["A"]["development"]["macro_f1"]
