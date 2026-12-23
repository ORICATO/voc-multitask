import numpy as np
from branch_search import render_detections
from quality import extract_quality


def aligned(det, shape, scales):
    boxes = det["boxes"]
    ratio = np.array(scales,dtype=np.float32)[det["labels"]-1,None]
    center = (boxes[:,:2]+boxes[:,2:])/2.
    half = (boxes[:,2:]-boxes[:,:2])/2.
    h,w = shape
    result = np.where(ratio==1.,boxes,np.c_[center-half*ratio,center+half*ratio])
    return {**det,"boxes":np.clip(result,0,[w,h,w,h]).astype(np.float32)}


def decode_variants(rows, catalogs, models):
    selections = {}
    for k,item in enumerate(catalogs):
        key = (item["nms"],item["threshold"])
        selections.setdefault(key, []).append(k)
    options = [{} for _ in rows]
    for (nms,thr),keys in selections.items():
        features = [extract_quality(row,nms,thr) for row in rows]
        if any(catalogs[k]["spec"][4] for k in keys):
            raise ValueError("This frozen detector uses no external box scorers")
        for i,(r,f) in enumerate(zip(rows,features,strict=True)):
            for k in keys:
                options[i][k] = render_detections(f,r,catalogs[k])
    return options
