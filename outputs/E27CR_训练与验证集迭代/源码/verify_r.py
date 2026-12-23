"""Evaluate the frozen R bundle on the original 315 validation IDs. No candidate search."""
import argparse,csv,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from rstudy import *
from rmodel import DEFAULT,load_r,lock
from inference import preprocess
from cache_study import hashed
from voc_kd_inputs.metrics import macro_f1,mean_iou
from collections import Counter

def protect(c,d,shape):
    assert len(c["scores"])==len(d["scores"])<=100
    def tuples(item):
        return [(int(l),float(s),tuple(b)) for b,l,s in zip(item["boxes"],item["labels"],item["scores"],strict=True)]
    small=area512(c["boxes"],shape)<64**2
    before=Counter(t for t,x in zip(tuples(c),small) if x)
    assert not before-Counter(tuples(d))
    return int(small.sum())

def report(dets,mats,truth,tags,names,net,out,meta,mask_modes):
    detail=[];rows=[];comp={}
    y=foreground(names)
    per_cls=average_f1(tags,y)
    table=read(ROOT/"baseline.json")["scores"]["S+"]
    for key,all_d in dets.items():
        cm=mats[mask_modes[key]]
        comp[key]={}
        for part in ["development","review","validation"]:
            allow=set(ids(part))
            ix=[i for i,n in enumerate(names) if n in allow]
            assert len(ix)==len(allow)
            gt=[truth[i] for i in ix];pred=[all_d[i] for i in ix]
            m=dsummary(pred,gt,True)
            f1=macro_f1(tags[ix],y[ix])
            np.testing.assert_allclose(f1,average_f1(tags[ix],y[ix]).mean(),rtol=0.,atol=1.e-10)
            miou,iou=mask_scores(cm[ix].sum(0))
            m.update(macro_f1=f1,mIoU=miou,mean=(f1+miou+m["AP50"])/3,integer_mean=(f1+miou+m['integer_AP50'])/3)
            if meta["batch_size"]==4:
                if key=="S+":
                    for k in ("AP50","AP75","mIoU","mean","macro_f1","integer_mean","hit50","fp50"):
                        assert abs(m[k]-table[part][k])<1e-6,(key,part,k,m[k],table[part][k])
                if key=="R" and part=="development":
                    for k in ("AP50","AP75","fp25","fp50","tp25","tp50","hit50","hit75"):
                        assert abs(m[k]-net.spec["dev"]["detector"][k])<1e-6,(k,m[k],net.spec["dev"]["detector"][k])
                    assert abs(m["mIoU"]-net.spec["dev"]["segmentation"])<1e-6
            comp[key][part]=m
            if part=="validation":
                ap=ap_for_boxes(pred,gt);strict=ap_for_boxes(pred,gt,threshold=.75)
                for j,k in enumerate(ZH):
                    detail.append(dict(recipe=key,category=k,F1=per_cls[j],AP50=ap[j],AP75=strict[j],IoU=iou[j+1]))
                detail.append(dict(recipe=key,category="背景",IoU=iou[0]))
            if part=="validation" or key in ("S+","R","Loc"):
                print(key,part,*[f"{k}={m[k]:.6f}" for k in ("AP50","AP75","mIoU","mean")],
                    "hits",m["hit50"],m["hit75"],"small",m["sHit50"],"tp/fp",m["tp50"],m["fp50"],flush=True)
            rows.append(dict(recipe=key,split=part,**m))
    save_csv(out/"by_class.csv",detail)
    save_csv(out/"metrics.csv",rows)
    meta["scores"]=comp
    write(out/"final.json",meta)
    for k,ds in dets.items():
        if k in ("S+","R","Loc","Add","Align","Rank","AddAlign"):
            arr={field:np.concatenate([d[field] for d in ds]) for field in ("boxes","scores","labels")}
            np.savez_compressed(out/(k+".npz"),counts=[len(d["boxes"]) for d in ds],ids=names,**arr)
    np.savez_compressed(out/"cm.npz",ids=names,**mats)

@torch.inference_mode()
def run(a):
    protocol()
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    names=ids("validation")
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load_r(a.full,device)
    assert net.spec==lock() and net.spec["splits"]==LISTS
    keys=["S+"]+a.variants
    data={k:[] for k in keys}
    modes={k:("base" if not net.spec["recipes"][k]["mask"] else ("ctx" if k=="Prototype" else "local" if k=="Local" else "both")) for k in keys}
    primary={v:k for k,v in modes.items()}
    cms={k:[] for k in primary}
    cls=[];truth=[];audit=[];calls=[];start=time.monotonic()
    hook=net.plus.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    try:
        for i in range(0,len(names),a.batch):
            group=names[i:i+a.batch]
            batch=[preprocess(image_path(j),512) for j in group]
            scored=net.compare(batch,keys)
            for j,sid in enumerate(group):
                g=annotation(sid);truth.append(g)
                target=seg_target(sid)
                orig=scored["S+"][j]
                cls.append(orig["class_present"])
                check=dict(image_id=sid,base_detection=hashed(orig,("boxes","labels","scores")),base_mask=hashed(orig,("mask",)))
                for key in keys:
                    r=scored[key][j]
                    for field in ("class_probabilities","class_present"):
                        np.testing.assert_array_equal(r[field],orig[field])
                    assert np.isfinite(r["boxes"]).all() and (r["boxes"][:,2:]>r["boxes"][:,:2]).all()
                    assert np.isfinite(r["scores"]).all() and ((0<=r["scores"])&(r["scores"]<=1.)).all()
                    assert r["mask"].shape==g["shape"] and r["mask"].max()<=20
                    count=protect(orig,r,g["shape"])
                    np.testing.assert_array_equal(r["mask"],scored[primary[modes[key]]][j]["mask"])
                    data[key].append({k:r[k] for k in ("boxes","labels","scores")})
                    if key=="R":
                        check.update(unchanged_classes=True,protected=count,total=len(r["boxes"]),
                                    final_detection=hashed(r,("boxes","labels","scores")),final_mask=hashed(r,("mask",)))
                for mode,key in primary.items():
                    mask=scored[key][j]["mask"]
                    cms[mode].append(confusion(mask,target))
                    if a.store and mode in ("base","both"):
                        path=out/mode
                        path.mkdir(exist_ok=True)
                        Image.fromarray(mask).save(path/(sid+".png"))
                audit.append(check)
            if i%80==0 or len(truth)==315:print(len(truth),"/315",round(time.monotonic()-start,1),flush=True)
    finally:hook.remove()
    assert calls==[min(a.batch,315-i) for i in range(0,315,a.batch)]
    save_csv(out/"image_checks.csv",audit)
    total=time.monotonic()-start
    report(data,{k:np.array(v) for k,v in cms.items()},truth,np.stack(cls),names,net,out,
           dict(checkpoint=digest(a.full),selection=digest(ROOT/"增量"/"selection.json"),device=device,n_images=len(names),
                batch_size=a.batch,batches=len(calls),backbone_images=sum(calls),elapsed_with_io=total,
                classification_same=len(audit),protected=sum(t.get("protected",0) for t in audit)),modes)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--batch",type=int,default=4,choices=[1,4])
    p.add_argument("--variants",nargs="+",default=["R","Loc","Det","Mask","Add","Align","Rank","AddAlign","Prototype","Local"])
    p.add_argument("--output",type=Path,default=ROOT/"评估")
    p.add_argument("--store",action="store_true")
    run(p.parse_args())

