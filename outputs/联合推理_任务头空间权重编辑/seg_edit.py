"""Closed-form chair/sofa edit of the VOC decoder's spatial classifier."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


PAIR = (9, 18)
NAMES = {9: "chair", 18: "sofa"}
PER_CLASS_IMAGES = 48
ROW_NORM_LIMIT = .08
RIDGE = .08


def _sites(mask, n):
    coords = np.argwhere(mask)
    if len(coords)>n:
        coords = coords[np.linspace(0,len(coords)-1,n,dtype=int)]
    return coords


def _sample_features(fused, geo, coords):
    """Two bilinear resizes matched to the decoder's original-coordinate logits."""
    y, x = torch.as_tensor(coords, device=fused.device, dtype=torch.float32).T
    oh, ow = geo.original_size
    h, w = geo.resized_size
    left, top = geo.pad_xy
    ch, cw = geo.canvas_size
    xx = ((x+.5)*w/ow-.5).clamp(0, w-1)
    yy = ((y+.5)*h/oh-.5).clamp(0, h-1)
    if geo.flipped:
        xx = (w-1)-xx
    xx = xx+left
    yy = yy+top
    # Each of the four canvas neighbours is itself bilinearly sampled at C2.
    x0,y0 = xx.floor(), yy.floor()
    frac_x,frac_y = xx-x0, yy-y0
    xx4 = torch.stack([x0, (x0+1).clamp(max=cw-1), x0, (x0+1).clamp(max=cw-1)])
    yy4 = torch.stack([y0, y0, (y0+1).clamp(max=ch-1), (y0+1).clamp(max=ch-1)])
    grid = torch.stack(((xx4+.5)*(2/cw)-1, (yy4+.5)*(2/ch)-1),dim=-1)[None]
    samples = F.grid_sample(fused, grid, mode="bilinear",padding_mode="border",align_corners=False)[0]
    weights = torch.stack(((1-frac_x)*(1-frac_y),frac_x*(1-frac_y),
                          (1-frac_x)*frac_y,frac_x*frac_y))
    return (samples*weights[None]).sum(1).T


def _read_gt(dataset, index):
    iid = dataset.ids[index]
    with Image.open(Path(dataset.base)/"trainval_segmentations"/f"{iid}.png") as im:
        return np.asarray(im).copy()


@torch.inference_mode()
def build(model, ds, train_ids):
    """Fit a static +/- edit on paired rows, retaining the original model and bias."""
    from overall_rules import prepare

    ids = list(train_ids)
    if ids!=list(ds.ids) or len(ids)!=len(set(ids)) or ds.train or model.training:
        raise ValueError("Expected aligned, unique unaugmented training IDs and eval-mode model")
    layer = model.heads.segmentation.classifier
    if tuple(layer.weight.shape)!=(21,128,1,1):
        raise ValueError("Unexpected segmentation classifier")
    device = layer.weight.device
    name = "heads.segmentation.classifier.weight"
    cfg = {"class_threshold":.5, "score_threshold":.05, "nms_iou":.6}
    # All inference uses the original parameters. Store selected 128-D feature rows on CPU.
    groups = {k:[] for k in ("chair_error","sofa_error","chair_hard","sofa_hard",
                             "chair_protect","sofa_protect","other_protect")}
    counter = {c:0 for c in PAIR}
    images = []
    activations = []
    max_residual = 0.
    capture = layer.register_forward_pre_hook(lambda _, inputs: activations.append(inputs[0].detach()))
    try:
        for i, iid in enumerate(ids):
            if min(counter.values())>=PER_CLASS_IMAGES:
                break
            gt = _read_gt(ds,i)
            present = [c for c in PAIR if counter[c]<PER_CLASS_IMAGES and (gt==c).sum()>=64]
            if not present:
                continue
            sample = ds[i]
            assert sample["image_id"]==iid
            geo = sample["geometry"]
            image = sample["image"][None].to(layer.weight)
            activations.clear()
            outs = model(image,[geo])
            raw = model.heads.predict(outs,[geo],**cfg)[0]
            ctx = prepare(raw,outs["segmentation"][0],geo)
            native = ctx.restored
            joint = native.clone()
            joint[1:] -= .75*ctx.image_penalty[:,None,None]
            joint += .8*ctx.box_boost
            winner = joint.argmax(0).cpu().numpy()
            chair_minus_sofa = (joint[PAIR[0]] - joint[PAIR[1]]).cpu().numpy()
            if len(activations)!=1:
                raise RuntimeError("Expected exactly one classifier invocation per image")
            dic = {}
            for c in present:
                rival = PAIR[1] if c==PAIR[0] else PAIR[0]
                sign = 1 if c==PAIR[0] else -1
                signed = sign*chair_minus_sofa
                target = gt==c
                dic[NAMES[c]+"_error"] = (_sites(target & (winner==rival),96),sign)
                dic[NAMES[c]+"_hard"] = (_sites(target & (winner==c) & (signed<1.25),48),sign)
                dic[NAMES[c]+"_protect"] = (_sites(target & (winner==c) & (signed>=1.25),64),0)
                counter[c]+=1
            background_and_others = (gt!=255) & (gt!=PAIR[0]) & (gt!=PAIR[1]) & (winner==gt)
            dic["other_protect"] = (_sites(background_and_others,96),0)
            image_counts = {}
            for group,(coords,sign) in dic.items():
                n = len(coords)
                image_counts[group] = n
                if not n:
                    continue
                y,x = coords.T
                feats = _sample_features(activations[0],geo,coords)
                # Check the interpolation and coordinate conversion using actual native logits.
                pair_weight = layer.weight[PAIR[0],:,0,0]-layer.weight[PAIR[1],:,0,0]
                recon = feats @ pair_weight + (layer.bias[PAIR[0]]-layer.bias[PAIR[1]])
                expected = (native[PAIR[0]]-native[PAIR[1]])[y,x]
                residual = float((recon.reshape(-1)-expected).abs().max())
                max_residual=max(residual,max_residual)
                if residual>1.e-2:
                    raise RuntimeError(f"Unaligned local decoder features, maximum absolute error {residual}")
                desired = np.zeros(n,np.float32)
                if sign:
                    # +/- row updates change the pairwise margin by twice the row response.
                    margin = sign*chair_minus_sofa[y,x]
                    goal = .75 if group.endswith("error") else 1.25
                    desired = (.5 * sign * np.clip(goal-margin,0,4.)).astype(np.float32)
                groups[group].append((feats.cpu(),torch.from_numpy(desired)))
            images.append({"id":str(iid),"sites":image_counts})
    finally:
        capture.remove()
    if not any(groups[g] for g in ("chair_error","sofa_error")):
        raise ValueError("No actual chair/sofa confusion observed in calibration")
    gram=torch.zeros((128,128),dtype=torch.float64)
    rhs=torch.zeros(128,dtype=torch.float64)
    weights={"chair_error":1., "sofa_error":1., "chair_hard":.15, "sofa_hard":.15,
             "chair_protect":.7, "sofa_protect":.7, "other_protect":1.2}
    totals={}
    for group,rows in groups.items():
        totals[group]=sum(len(x) for x,y in rows)
        if not rows:
            continue
        # Equal weight per eligible image within each group, then balance group objectives.
        w=weights[group]/len(rows)
        for x,y in rows:
            x,y=x.double(),y.double()
            gram.add_(x.T @ x, alpha=w/len(x))
            rhs.add_(x.T @ y, alpha=w/len(x))
    gram.diagonal().add_(RIDGE*gram.diagonal().mean().clamp_min(1.e-9))
    direction=torch.linalg.solve(gram,rhs).float()
    original=layer.weight.detach().float().cpu()
    norms=[float(original[c].norm()) for c in PAIR]
    direction*=min(1.,ROW_NORM_LIMIT*min(norms)/max(1.e-12,float(direction.norm())))
    if not torch.isfinite(direction).all() or not direction.abs().any():
        raise RuntimeError("Degenerate fitted chair/sofa correction")
    patch=torch.zeros_like(original)
    patch[PAIR[0],:,0,0]=direction
    patch[PAIR[1],:,0,0]=-direction
    stats=dict(images=images,image_count=len(images),images_by_class={NAMES[c]:v for c,v in counter.items()},
               sites=totals,group_weights=weights,ridge=RIDGE,fractional_row_norm_cap=ROW_NORM_LIMIT,
               signed_rows={"chair":1,"sofa":-1},row_norm_fractions={NAMES[c]:float(direction.norm()/original[c].norm()) for c in PAIR},
               max_native_pair_margin_reconstruction_error=max_residual,
               inference={"cls":"box_and_mask","det":"box_mask","seg":"image_and_box","settings":cfg},
               protection="Zero requested change on correct high-margin pair pixels and correct other classes; bias fixed.",
               sampled_class_min_gt_area=64)
    return {name:patch},stats
