"""Evaluate the frozen detector with a constant scale convention. No model selection in this file."""
from settings import area512,WORK,NAMES,ZH,ids,annotation,ROOT,read
import numpy as np
from val_metrics import match_one_image, ap_from_matches, quantize_boxes, ap_for_boxes, overlaps
from voc_kd_inputs.metrics import detection_map

KEYS=("boxes","scores","labels")
def cached(source,sid):
    with np.load(WORK/"pool"/source/(sid+".npz"),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
def reference(ref):
    return {k:ref[k] for k in KEYS}
def getset(split):
    names=ids(split)
    return names,[cached("ref",i) for i in names],[annotation(i) for i in names]
def integer(det,gt):
    b,keep=quantize_boxes(det['boxes'],gt['shape'])
    order=np.argsort(-det['scores'],kind='stable')
    order=order[keep[order]]
    return dict(boxes=b[order],labels=det['labels'][order],scores=np.array([float(format(s,'.9g')) for s in det['scores'][order]]))
def flat_info(det,gt,threshold=.50):
    sizes=[];best=[];hits=[];imgs=[];offset=0
    for i,(p,g) in enumerate(zip(det,gt,strict=True)):
        m=match_one_image(p,g,threshold=threshold)
        hit=np.zeros(len(g["labels"]),dtype=float)-1
        good=m>=0
        hit[m[good]]=p["scores"][good]
        hits.append(hit)
        sizes.append(area512(g["boxes"],g['shape']))
        best.append(np.where(good,m+offset,-1))
        offset+=len(hit)
        imgs.append(np.full(len(m),i))
    return np.concatenate(best),np.concatenate(hits),np.concatenate(sizes),np.concatenate(imgs)
def metrics(det,gt,verify=False):
    sizes_pred=np.concatenate([area512(d["boxes"],g["shape"]) for d,g in zip(det,gt)])
    conf,labels=[np.concatenate([d[k] for d in det]) for k in ("scores","labels")]
    glabels=np.concatenate([g["labels"] for g in gt])
    counts=np.bincount(glabels,minlength=21)
    dense=np.concatenate([np.full(len(g["labels"]),len(g["labels"])>=4) for g in gt])
    out={}
    for iou in (50,75):
        link,matched,sizes,imgs=flat_info(det,gt,iou/100)
        good=link>=0
        ap=ap_from_matches(conf,labels,good,counts)
        out[f"AP{iou}"]=float(ap.mean())
        out[f"hit{iou}"]=int(good.sum())
        small=sizes<32**2
        keep=(good&small[link])|(~good&(sizes_pred<32**2))
        ns=np.bincount(glabels[small],minlength=21)
        sap=ap_from_matches(conf[keep],labels[keep],good[keep],ns)
        out[f"sAP{iou}"]=float(sap[ns[1:]>0].mean()) if small.any() else 0.
        out[f"sHit{iou}"]=int((small&(matched>=0)).sum())
        if verify:
            check,percat=detection_map(det,gt,iou_threshold=iou/100)
            np.testing.assert_allclose(percat,ap,atol=1.e-10,rtol=0.)
            assert abs(check-out[f"AP{iou}"])<1.e-10
        if iou!=50:continue
        out.update(n_images=len(det),targets=len(sizes),small=int(small.sum()),n_sclasses=int((ns[1:]>0).sum()),
            small_hits_images=int(len(np.unique(imgs[good&small[link]]))),
            sRecall=out["sHit50"]/max(1,int(small.sum())),dense_hit=int((dense&(matched>=0)).sum()),
            others=int((~small&(matched>=0)).sum()),total_boxes=len(link),
            pred_small=int((sizes_pred<1024).sum()))
        for threshold in (.05,.10,.25,.50):
            s=str(int(100*threshold)).zfill(2)
            tp=int(((conf>=threshold)&good).sum())
            fp=int(((conf>=threshold)&~good).sum())
            out["tp"+s]=tp;out["fp"+s]=fp
            out["small_tp"+s]=int((small&(matched>=threshold)).sum())
            out["small_fp"+s]=int(((sizes_pred<32**2)&(conf>=threshold)&~good).sum())
        first10=np.concatenate([np.argsort(np.argsort(-d["scores"],kind="stable"),kind="stable")<10 for d in det])
        out["sHits_top10"]=int((good&small[link]&first10).sum())
    if verify:
        out["integer_AP50"]=float(ap_for_boxes([integer(d,g) for d,g in zip(det,gt)],gt,unmatched=True).mean())
    return out
def quick(name,met):
    print(f'{name:20}',*(f'{k}={round(met[k],4)}' for k in ('AP50','AP75','hit50','sHit50','sAP50','sHit75','sHits_top10','small_tp10','small_fp10','fp25','fp50')),flush=True)
if __name__=="__main__":
    for split in ("development","validation"):
        _,ref,gt=getset(split)
        row=metrics([reference(r) for r in ref],gt,True)
        print(split,row)

