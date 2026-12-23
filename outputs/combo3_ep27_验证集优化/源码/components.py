"""Use coarse mask components to refine coordinates and supply low-ranked detections."""
import numpy as np
from scipy import ndimage

from evaluation import overlaps


def regions(mask, scale=1):
    stride = 2 if max(mask.shape) > 256 else 1
    reduced = mask[::stride,::stride]
    h,w = mask.shape
    boxes, labels, densities = [], [], []
    for label in np.unique(reduced):
        if label == 0:
            continue
        fg = reduced==label
        segments, _ = ndimage.label(fg,structure=np.ones((3,3),dtype=np.uint8))
        sizes = np.bincount(segments.ravel())
        for i, sl in enumerate(ndimage.find_objects(segments)):
            count = sizes[i+1]
            if count*stride**2 < max(14, .00014*h*w)*scale:
                continue
            ys,xs = sl
            width, height = (xs.stop-xs.start)*stride,(ys.stop-ys.start)*stride
            if min(width,height)<3:
                continue
            y0,x0 = ys.start*stride,xs.start*stride
            boxes.append([x0, y0, min(w,x0+width), min(h,y0+height)])
            labels.append(label)
            densities.append(count*stride**2/(width*height))
    return np.asarray(boxes,dtype=np.float32).reshape(-1,4), np.asarray(labels,dtype=np.int64), np.asarray(densities)


def component_info(mask, det, p):
    h,w = mask.shape
    boxes, labels, density = regions(mask)
    if not len(boxes):
        return boxes, labels, density, np.zeros(len(det["boxes"])), det["boxes"].copy()
    wh = np.maximum(1,boxes[:,2:]-boxes[:,:2])
    edges = np.clip(np.c_[boxes[:,:2]-.07*wh-1.5,boxes[:,2:]+.07*wh+1.5],0,[w,h,w,h]).astype(np.float32)
    cross = overlaps(det["boxes"],edges)
    cross[det["labels"][:,None]!=labels[None,:]]=0.
    best = cross.max(1,initial=0)
    nearest = np.where((best>=.25)[:,None], edges[cross.argmax(1)],det["boxes"])
    support = (np.minimum(1,cross*3)*det["scores"][:,None]).max(0,initial=0)
    size = np.sqrt(np.minimum(1.,wh.prod(1)/(.02*h*w)))
    scores = (.12+.5*support+.15*p[labels-1]+.16*size)*np.sqrt(np.minimum(1,density/.38))
    return edges,labels,scores,best,nearest


def integrate(det, info, spec):
    gain, fraction, supply, cutoff = spec
    proposals,pcls,conf,best,nearest = info
    coords = det["boxes"]+fraction*(nearest-det["boxes"])
    weights = det["scores"] * ((1-gain)+gain*np.minimum(1,best*1.6))
    categories = det["labels"]
    if supply and len(proposals):
        matrix = overlaps(coords,proposals)
        matrix[categories[:,None]!=pcls[None,:]] = 0.
        eligible = ((matrix*(weights[:,None] >= .05)).max(0,initial=0) < cutoff)
        coords = np.concatenate((coords,proposals[eligible]))
        weights = np.concatenate((weights,conf[eligible]*supply))
        categories = np.concatenate((categories,pcls[eligible]))
    sort = np.argsort(-weights,kind="stable")[:100]
    return {"boxes":coords[sort],"labels":categories[sort],"scores":np.clip(weights[sort],0,1)}
