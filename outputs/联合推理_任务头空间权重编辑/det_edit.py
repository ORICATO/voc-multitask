"""Closed-form edits of two shared spatial FCOS filters from training boxes."""
import hashlib
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def _target_flags(boxes, image_area):
    size = (boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    inter = np.maximum(0,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-
                       np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(axis=2)
    np.fill_diagonal(inter,0)
    crowd = np.any(inter >= .5*size[:,None],axis=1)
    return size<.01*image_area,crowd


def _choose(ds, ids):
    order = sorted(ids,key=lambda x:hashlib.sha256(("fcos-spatial/"+x).encode()).digest())
    selected = []
    groups = {"tiny":[], "crowd":[], "control":[]}
    for iid in order:
        xml = ET.parse(Path(ds.base)/"trainval_annotations"/(iid+".xml"))
        area = int(xml.findtext("size/width"))*int(xml.findtext("size/height"))
        boxes = np.array([[int(o.findtext("bndbox/"+key))-(j<2)
                           for j,key in enumerate(("xmin","ymin","xmax","ymax"))]
                          for o in xml.findall("object")]).reshape(-1,4)
        tiny,crowd = _target_flags(boxes,area)
        if tiny.any(): groups["tiny"].append(iid)
        if crowd.any(): groups["crowd"].append(iid)
        if not (tiny.any() or crowd.any()): groups["control"].append(iid)
    for key,limit in (("tiny",24),("crowd",24),("control",8)):
        selected.extend([i for i in groups[key] if i not in selected][:limit])
    return selected,{key:len(items) for key,items in groups.items()}


def _pick(mask,limit):
    indices = mask.nonzero(as_tuple=True)[0]
    if len(indices)>limit:
        positions = torch.linspace(0,len(indices)-1,limit,device=indices.device).long()
        indices = indices[positions]
    return indices


def _contrasts(feature,indices):
    # Same zero padding as the original classifier and regressor.
    w = feature.shape[-1]
    yy,xx = indices//w+1,indices%w+1
    x = F.pad(feature,(1,1,1,1))[0]
    center = x[:,yy,xx]
    hz = center-.5*(x[:,yy,xx-1]+x[:,yy,xx+1])
    vt = center-.5*(x[:,yy-1,xx]+x[:,yy+1,xx])
    return torch.cat((hz,vt),0).T.float().cpu().numpy().astype(np.float64)


def _filter(samples, targets, original, cap):
    # Groups are normalized independently so common background does not dominate
    # the annotated targets simply through its much larger spatial extent.
    gram = np.zeros((256,256),float)
    rhs = np.zeros((256,original.shape[0]),float)
    for group, weight in (("target",1.),("anchor",1.)):
        if not samples[group]:
            continue
        x = np.concatenate(samples[group])
        gram += (weight/len(x))*(x.T@x)
        if group=="target":
            rhs += (weight/len(x))*(x.T@np.concatenate(targets))
    ridge = .20*max(gram.diagonal().mean(),1e-9)
    gram.flat[::257] += ridge
    hz,vt = np.split(np.linalg.solve(gram,rhs).T,2,axis=1)
    w = original.detach().cpu().double().numpy()
    delta = np.zeros_like(w)
    delta[:,:,1,1]=hz+vt
    delta[:,:,1,0]=delta[:,:,1,2]=-.5*hz
    delta[:,:,0,1]=delta[:,:,2,1]=-.5*vt
    # Independent output-channel budget preserves rare classes and regression scales.
    axes=(1,2,3)
    dn = np.sqrt((delta**2).sum(axes))
    wn = np.sqrt((w**2).sum(axes))
    delta *= np.minimum(1.,cap*wn/np.maximum(dn,1e-30))[:,None,None,None]
    out = torch.from_numpy(delta.astype(np.float32))
    if not torch.isfinite(out).all() or not torch.any(out):
        raise ValueError("No finite, nonzero spatial filter edit")
    stats = {"relative_l2":float(np.linalg.norm(delta)/np.linalg.norm(w)),"per_output_cap":cap,
             "max_abs_spatial_sum":float(out.sum((2,3)).abs().max()), "ridge_fraction":.2}
    return out,stats


@torch.inference_mode()
def build(model, ds, train_ids):
    from voc_heads.assignment import assign_points, make_points, valid_points, STRIDES
    ids = list(train_ids)
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("Provide nonempty unique training IDs")
    if model.training:
        raise ValueError("Use eval mode for deterministic calibration")
    lookup = {iid:i for i,iid in enumerate(ds.ids)}
    selected,pool = _choose(ds,ids)
    head=model.heads.detection
    device=head.classifier.weight.device
    modules={"classifier":head.classifier,"regressor":head.regressor}
    if any(m.weight.shape[1:]!=(128,3,3) or m.padding!=(1,1) or m.stride!=(1,1) for m in modules.values()):
        raise ValueError("Expected native 128-channel stride-1 FCOS 3x3 heads")
    xs={n:{"target":[],"anchor":[]} for n in modules}
    ys={n:[] for n in modules}
    captured={n:[] for n in modules}
    handles=[m.register_forward_pre_hook(lambda mod,args,key=n: captured[key].append(args[0].detach()))
             for n,m in modules.items()]
    nlevels=Counter()
    ntype=Counter()
    nclass=Counter()
    anchors=0
    try:
        for iid in selected:
            s=ds[lookup[iid]]
            geo=s["geometry"]
            for f in captured.values(): f.clear()
            outs=head(model.backbone(s["image"][None].to(device)))
            boxes=s["boxes"].float().to(device)
            labels=s["labels"].long().to(device)
            small,crowd=_target_flags(boxes.cpu().numpy(),np.prod(geo.resized_size))
            small=torch.from_numpy(small).to(device)
            crowd=torch.from_numpy(crowd).to(device)
            points,strides=make_points([o.class_logits.shape[-2:] for o in outs],device)
            matched,offset=assign_points(points,strides,valid_points(points,geo),boxes,labels,
                                         boundaries=head.boundaries)
            offset0=0
            for level,out in enumerate(outs):
                count=out.class_logits.shape[-2]*out.class_logits.shape[-1]
                match=matched[offset0:offset0+count]
                truth=offset[offset0:offset0+count]
                offset0+=count
                target=torch.zeros_like(match,dtype=torch.bool)
                fg=match>=0
                target[fg]=(small|crowd)[match[fg]]
                pos=_pick(target,24)
                # Protect other GT locations and high-scoring unmatched background points.
                other=_pick(fg & ~target,12)
                bg=(match==-1).nonzero(as_tuple=True)[0]
                logits=out.class_logits[0].flatten(1).T.float()
                if bg.numel():
                    peak=logits[bg].amax(1)
                    bg=bg[peak.topk(min(12,len(bg))).indices]
                fixed=torch.cat((other,bg))
                anchors+=len(fixed)
                for n in modules:
                    if len(fixed):
                        xs[n]["anchor"].append(_contrasts(captured[n][level],fixed))
                    if len(pos):
                        xs[n]["target"].append(_contrasts(captured[n][level],pos))
                if not len(pos):
                    continue
                obj=match[pos]; c=labels[obj]-1
                # Emphasize weak true-class logits, bounded to avoid extreme targets.
                y=torch.zeros((len(pos),20),device=device)
                y[torch.arange(len(pos),device=device),c]=(.4-logits[pos,c].sigmoid()).clamp(0,.4)*1.5
                ys["classifier"].append(y.cpu().numpy())
                # FCOS distance = softplus(raw*level_scale)*stride. Fit bounded corrections
                # in the pre-scale output of the native regressor for each L/T/R/B channel.
                d=(out.distances[0].flatten(1).T[pos]/STRIDES[level]).clamp_min(1e-5)
                t=(truth[pos]/STRIDES[level]).clamp_min(1e-5)
                inverse=lambda x: x+torch.log(-torch.expm1(-x))
                scale=float(head.scales[level].item())
                if abs(scale)<1e-5:
                    raise ValueError("Degenerate FCOS regression scale")
                delta=((inverse(t)-inverse(d))/scale).clamp(-.75,.75)
                ys["regressor"].append(delta.cpu().numpy())
                nlevels["P"+str(level+3)]+=len(pos)
                ntype["tiny"]+=int(small[obj].sum()); ntype["crowd"]+=int(crowd[obj].sum())
                nclass.update(labels[obj].cpu().tolist())
    finally:
        for handle in handles: handle.remove()
    if not ys["classifier"] or anchors==0:
        raise ValueError("Calibration contained no FCOS-assigned tiny/crowded targets or no control points")
    patch={}
    stats=dict(calibration_ids=selected,training_pool=pool,targets_by_level=dict(nlevels),
               target_sites=sum(nlevels.values()),target_sites_by_flag=dict(ntype),target_sites_by_voc_id=dict(nclass),
               anchor_sites=anchors,tiny_area_fraction=.01,crowd_intersection_over_object=.5,
               shared_kernel_basis="center minus horizontal or vertical neighbor mean; space sum zero",
               layers={})
    for n,module in modules.items():
        key=f"heads.detection.{n}.weight"
        patch[key],stats["layers"][key]=_filter(xs[n],ys[n],module.weight,.035 if n=="classifier" else .025)
    return patch,stats
