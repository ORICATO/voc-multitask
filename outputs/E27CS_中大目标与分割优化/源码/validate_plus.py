"""Final validation of fixed deployment policies and task ablations."""
import argparse,time,csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from plus import DEFAULT,load_plus,lock
from settings import ROOT,WORK,ids,image_path,area512,annotation,check_splits,read,write,digest,ZH,NAMES
from cache_study import hashed
from inference import preprocess
from protocol import foreground,dsummary,seg_target,dset,save_csv,mask_scores,confusion,average_f1,ap_for_boxes
from voc_kd_inputs.metrics import macro_f1,mean_iou
from val_metrics import match_one_image

def protect(before,after,shape):
    assert len(before["boxes"])==len(after["boxes"])<=100
    def tuples(item):
        return [(int(l),float(s),tuple(b)) for b,l,s in zip(item["boxes"],item["labels"],item["scores"])]
    small=area512(before["boxes"],shape)<64**2
    from collections import Counter
    old=Counter(t for t,x in zip(tuples(before),small) if x)
    assert not old-Counter(tuples(after))
    return int(small.sum())

def report(all_dets,per_image_masks,truth,tag,order,names,net,out,report):
    detail=[];rows=[];comp={}
    y=foreground(names)
    per_cls=average_f1(tag,y)
    for name in order:
        cfg=net.selection["plans"][name]
        det=all_dets[name]
        cm=per_image_masks[cfg["seg"]["name"]]
        comp[name]={}
        for part in ["development","review","validation"]:
            allow=set(ids(part))
            ix=[i for i,n in enumerate(names) if n in allow]
            if not ix:continue
            if len(ix)!=len(allow):raise ValueError("Incomplete partition")
            gt=[truth[i] for i in ix];pred=[det[i] for i in ix]
            m=dsummary(pred,gt,True)
            f1=macro_f1(tag[ix],y[ix])
            np.testing.assert_allclose(f1,average_f1(tag[ix],y[ix]).mean(),rtol=0.,atol=1.e-10)
            miou,iou=mask_scores(cm[ix].sum(0))
            m.update(macro_f1=f1,mIoU=miou,mean=(f1+miou+m["AP50"])/3,integer_mean=(f1+miou+m['integer_AP50'])/3)
            if part=="development" and "development" in cfg:
                for k,v in cfg["development"].items():
                    if abs(v-m[k])>1.e-6:print("DEV metric rounding check",name,k,v,m[k])
            comp[name][part]=m
            if part=="validation":
                ap=ap_for_boxes(pred,gt);strict=ap_for_boxes(pred,gt,threshold=.75)
                for j,k in enumerate(ZH):
                    detail.append(dict(recipe=name,category=k,macro_F1=per_cls[j],AP50=ap[j],AP75=strict[j],IoU=iou[j+1]))
                detail.append(dict(recipe=name,category="背景",IoU=iou[0]))
            print(name,part,*[f"{k}={m[k]:.6f}" for k in ("AP50","AP75","mIoU","mean")],
                "box hits",m["hit50"],m["hit75"],"small",m["sHit50"],"tp/fp",m["tp50"],m["fp50"],flush=True)
            rows.append(dict(recipe=name,split=part,**m))
    save_csv(out/"by_class.csv",detail)
    save_csv(out/"metrics.csv",rows)
    report["scores"]=comp
    write(out/"final.json",report)
    for key in order:
        if key in ("S","S+","Loc","Balance","Lite","RankOnly","GeometryOnly"):
            ds=all_dets[key]
            arr={k:np.concatenate([d[k] for d in ds]) for k in ("boxes","scores","labels")}
            np.savez_compressed(out/(key+".npz"),counts=[len(d["boxes"]) for d in ds],ids=names,**arr)
    np.savez_compressed(out/"cm.npz",ids=names,**per_image_masks)

@torch.inference_mode()
def run(a):
    check_splits()
    out=a.output
    out.mkdir(exist_ok=True,parents=True)
    names=ids("validation")
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load_plus(a.full,device)
    assert net.selection==lock()
    keys=["S"]+a.variants
    base_check={}
    if (WORK/"refhash.csv").exists() and a.batch==4:
        with (WORK/"refhash.csv").open(encoding="utf-8-sig") as file:
            base_check={r["image_id"]:r for r in csv.DictReader(file)}
    data={k:[] for k in keys}
    modes={net.selection["plans"][k]["seg"]["name"]:k for k in keys}
    cms={k:[] for k in modes}
    cls=[];truth=[];audit=[];calls=[];start=time.monotonic()
    hook=net.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
    try:
        for i in range(0,len(names),a.batch):
            group=names[i:i+a.batch]
            batch=[preprocess(image_path(j),512) for j in group]
            scored=net.compare(batch,keys)
            for j,sid in enumerate(group):
                g=annotation(sid);truth.append(g)
                target=seg_target(sid)
                orig=scored["S"][j]
                cls.append(orig["class_present"])
                check=dict(image_id=sid,S_detection=hashed(orig,("boxes","labels","scores")),S_mask=hashed(orig,("mask",)))
                if base_check:
                    assert check["S_detection"]==base_check[sid]["S_detection"] and check["S_mask"]==base_check[sid]["mask"]
                for key in keys:
                    r=scored[key][j]
                    for field in ("class_probabilities","class_present"):
                        np.testing.assert_array_equal(r[field],orig[field])
                    assert np.isfinite(r["boxes"]).all() and (r["boxes"][:,2:]>r["boxes"][:,:2]).all()
                    assert np.isfinite(r["scores"]).all() and ((0<=r["scores"])&(r["scores"]<=1.)).all()
                    assert r["mask"].shape==g["shape"] and r["mask"].max()<=20
                    count=protect(orig,r,g["shape"])
                    data[key].append(dset(r))
                    if key=="S+":
                        check.update(unchanged_classes=True,protected=count,total=len(r["boxes"]),
                                    final_detection=hashed(r,("boxes","labels","scores")),final_mask=hashed(r,("mask",)))
                for mask_mode,key in modes.items():
                    mask=scored[key][j]["mask"]
                    cms[mask_mode].append(confusion(mask,target))
                    if a.store and mask_mode in ("S","fusion"):
                        path=out/mask_mode
                        path.mkdir(exist_ok=True)
                        Image.fromarray(mask).save(path/(sid+".png"))
                audit.append(check)
            if i%80==0 or len(truth)==315:print(len(truth),"/315",round(time.monotonic()-start,1),flush=True)
    finally:hook.remove()
    assert calls==[min(a.batch,315-i) for i in range(0,315,a.batch)]
    save_csv(out/"image_checks.csv",audit)
    total=time.monotonic()-start
    report(data,{k:np.array(v) for k,v in cms.items()},truth,np.stack(cls),keys,names,net,out,
           dict(checkpoint=digest(a.full),selection=digest(ROOT/"增量参数"/"selection.json"),device=device,n_images=len(names),
                batch_size=a.batch,batches=len(calls),backbone_images=sum(calls),elapsed_with_io=total,
                classification_same=len(audit),protected=sum(t.get("protected",0) for t in audit),S_checks=len(base_check)))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--batch",type=int,default=4,choices=[1,4])
    p.add_argument("--variants",nargs="+",default=["S+","Balance","Loc","Lite","BoxOnly","MaskOnly","GuideOnly","RankOnly","GeometryOnly"])
    p.add_argument("--output",type=Path,default=ROOT/"评估")
    p.add_argument("--store",action="store_true")
    run(p.parse_args())

