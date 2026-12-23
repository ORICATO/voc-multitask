"""Paired image-level bootstrap for the locked predictions, conditional on recipe choice."""
import numpy as np

from evaluation import confusion, match_one_image


def paired_parts(predictions, truth):
    labels, gt, masks = truth
    predicted = np.stack([r["class_present"] for r in predictions])
    cls = np.stack([predicted & (labels==1),predicted & (labels==-1),~predicted & (labels==1)],axis=1)
    matrices = np.stack([confusion(r["mask"],t) for r,t in zip(predictions,masks,strict=True)])
    diag = matrices.diagonal(axis1=1,axis2=2)
    union = matrices.sum(1)+matrices.sum(2)-diag
    ground_count = np.stack([np.bincount(g["labels"].astype(int),minlength=21)[1:] for g in gt])
    matched = [match_one_image(r,g)>=0 for r,g in zip(predictions, gt, strict=True)]
    labels = np.concatenate([r["labels"] for r in predictions])
    confidence = np.concatenate([r["scores"] for r in predictions])
    correct = np.concatenate(matched)
    images = np.repeat(np.arange(len(gt)), [len(r["labels"]) for r in predictions])
    rank = np.argsort(-confidence,kind="stable")
    streams = []
    for c in range(1,21):
        order = rank[labels[rank]==c]
        # All detections below the last TP have no effect on interpolated AP, for any resample.
        end = np.flatnonzero(correct[order])
        indices = order[:end[-1]+1] if len(end) else []
        streams.append((images[indices], correct[indices]))
    return cls.astype(float),diag.astype(float),union.astype(float),ground_count.astype(float),streams


def resampled(parts, multiplicities):
    cls, diagonal,union,counts,streams=parts
    n = len(multiplicities)
    vals=(multiplicities @ cls.reshape(len(cls),-1)).reshape(n,3,20)
    f1 = (2*vals[:,0]/np.maximum(1,vals.sum(1)+vals[:,0])).mean(1)
    pools = multiplicities @ union
    iou = ((multiplicities @ diagonal)/np.maximum(pools,1)).sum(1)/np.maximum(1,(pools>0).sum(1))
    gt = multiplicities @ counts
    ap=np.zeros((n,20))
    for c,(ids,hits) in enumerate(streams):
        if not len(ids):
            continue
        weight=multiplicities[:,ids]
        positive=weight[:,hits]
        ranks=weight.cumsum(1)[:,hits]
        precision=positive.cumsum(1)/np.maximum(ranks,1)
        # For a repeated TP its last copy has the best prefix precision.
        envelope=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
        ap[:,c]=(envelope*positive).sum(1)/np.maximum(gt[:,c],1)
    mean_ap=ap.mean(1)
    return np.stack((f1,mean_ap,iou,(f1+mean_ap+iou)/3),axis=-1)


def measure(predictions, truth, draws=1000):
    n=len(predictions)
    rng=np.random.default_rng(20261212)
    rows=[np.ones((1,n),dtype=float)]
    rows.append(rng.multinomial(n, np.full(n,1/n), size=draws).astype(float))
    weights=np.vstack(rows)
    components=paired_parts(predictions,truth)
    return np.vstack([resampled(components,weights[j:j+64]) for j in range(0,len(weights),64)])


def interval_report(dataset, distributions, reference):
    result=[]
    for name,value in distributions.items():
        if name==reference:
            continue
        delta=100*(value-distributions[reference])
        for j,key in enumerate(("macro_f1","mAP50","mIoU","mean")):
            lo,hi=np.percentile(delta[1:,j],[2.5,97.5])
            result.append({"dataset":dataset,"recipe":name,"metric":key,"baseline":reference,
                           "gain_pp":float(delta[0,j]),"low95_pp":float(lo),"high95_pp":float(hi),
                           "bootstrap_images":len(delta)-1,"seed":20261212})
    return result
