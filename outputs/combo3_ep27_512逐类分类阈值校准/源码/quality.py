import numpy as np
from evaluation import overlaps, OUT
from fusion import decode, mask_ratio, pool_at


def concentrations(row, det):
    """Measure mask occupancy at the center, inside edges and in the exterior ring."""
    h, w = row["shape"]
    box = det["boxes"]
    center = (box[:, :2]+box[:, 2:])*.5
    half = (box[:, 2:]-box[:, :2])*.5
    q = np.linspace(-1.20,1.20,17,dtype=np.float32)
    grid = center[:,:,None]+half[:,:,None]*q
    x = np.floor(grid[:,0]).astype(np.int32).clip(0,w-1)
    y = np.floor(grid[:,1]).astype(np.int32).clip(0,h-1)
    sampled = row["mask"][y[:,:,None],x[:,None,:]] == det["labels"][:,None,None]
    middle = sampled[:,2:15,2:15]
    scores = [sampled[:,5:12,5:12].mean((1,2)),middle.mean((1,2)),
              (sampled.sum((1,2))-middle.sum((1,2)))/120]
    for axis in (1,2):
        mean = sampled.mean(axis)
        scores.extend([mean[:,2:5].mean(1),mean[:,12:15].mean(1),mean[:,:2].mean(1),mean[:,15:].mean(1)])
    return scores


def vote_fields(row, det, pool):
    """Keep box regression votes separate from the scores used by the other tasks."""
    n = len(det["scores"])
    h, w = row["shape"]
    boxes = det["boxes"]
    area = np.maximum(1, (boxes[:,2:]-boxes[:,:2]).prod(1))
    wh = np.maximum(1,boxes[:,2:]-boxes[:,:2])
    strength = np.zeros((n, 7), np.float32)
    votes = np.broadcast_to(boxes[None,:,:],(5,n,4)).copy()
    for cls in np.unique(det["labels"]):
        valid = det["labels"]==cls
        inside = pool["labels"]==cls
        support = pool["boxes"][inside]
        weight = pool["scores"][inside]
        iou = overlaps(boxes[valid],support)
        if not iou.size:
            continue
        for j,(threshold,power) in enumerate(((.45,1.),(.55,2.),(.65,3.),(.75,2.),(.50,5.))):
            scores = (iou >= threshold) * (weight**power)[None,:]
            total = scores.sum(1)
            can_vote = total>0
            averaged = (scores @ support)/np.maximum(1.e-9,total[:,None])
            votes[j,valid] = np.where(can_vote[:,None],averaged,boxes[valid])
        supported = (iou>=.55)
        s = supported * weight[None,:]
        strength[valid,0] = np.maximum(s.sum(1) - det["scores"][valid],0.)
        strength[valid,1] = (supported & (weight[None,:]>.20)).sum(1)
        strength[valid,2] = s.max(1)
        strength[valid,3] = (s*iou).sum(1)/np.maximum(s.sum(1),1.e-7)
        strength[valid,4] = np.minimum(iou,1).sum(1)
        strength[valid,5] = (((iou>.45)&(iou<.75))*weight[None,:]).sum(1)
        strength[valid,6] = (iou**3 @ (weight**2))**.5
    local = overlaps(boxes, boxes)
    np.fill_diagonal(local, 0)
    same = det["labels"][:,None] == det["labels"][None,:]
    neighbors = local * det["scores"][None,:]
    local_mass = neighbors.sum(1)
    max_peer = (neighbors*same).max(1,initial=0)
    max_other = (neighbors*~same).max(1,initial=0)
    obj = det["scores"]
    ratio = mask_ratio(row["mask"],boxes,det["labels"])
    hist = np.bincount(row["mask"].ravel(),minlength=21)[det["labels"]]
    fraction = hist/(h*w)
    cp = row["p"][det["labels"]-1]
    core,inner,ring,*edges = concentrations(row,det)
    balance = np.minimum(1, area*inner / np.maximum(hist,1))
    norm = np.tile(wh,(1,2))
    shift = np.abs((votes[1]-boxes)/norm)
    features = np.column_stack([
        obj, ratio, inner, core, ring, balance, inner-ring, np.sqrt(np.minimum(1, ratio*4)),
        area/(h*w), wh[:,0]/w, wh[:,1]/h, wh[:,0]/wh[:,1], det["level"],
        hist, fraction, cp, local_mass, max_peer, max_other,
        strength, shift.sum(1), shift.max(1), *edges,
    ]).astype(np.float32)
    return {"features":features, "votes":votes, "support":ratio, "inner":inner, "ring":ring,
            "prob":cp,"mass":strength[:,0],"agreement":strength[:,3],"cover":balance}


def extract_quality(row, nms=.5, threshold=.05):
    det = decode(row,nms,threshold)
    pool = pool_at(row,threshold)
    feat = vote_fields(row, det, pool)
    return {**det, **feat}


def load_models():
    import lightgbm as lgb
    return {name:lgb.Booster(model_str=(OUT/f"box_{name}.txt").read_text(encoding="utf-8"))
            for name in ("hit","iou")}


def add_models(records, models):
    arrays = np.vstack([r["features"] for r in records])
    for name,booster in models.items():
        preds = np.clip(booster.predict(arrays,num_threads=2),.0001, .9999)
        start = 0
        for r in records:
            r[name] = preds[start:start+len(r["scores"])]
            start += len(r["scores"])
