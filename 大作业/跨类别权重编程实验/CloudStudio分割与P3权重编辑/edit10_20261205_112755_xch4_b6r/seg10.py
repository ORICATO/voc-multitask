"""Fit one foreground/background feature contrast on A and test locked candidates on B."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PARAM = "heads.segmentation.classifier."
NAMES = ("identity", "bias_minus050", "direction_001", "direction_002")
PLANT = 16  # VOC pottedplant uses semantic channel 16, with background at 0.
MARGIN_EDGES = (.25, .50, 1., 2., 4., 8.)


def restored(chw, geo):
    """Same two bilinear interpolations and unpadded window as SegmentationHead.predict."""
    assert not geo.flipped
    up = F.interpolate(chw[None].float(), size=geo.canvas_size, mode="bilinear", align_corners=False)
    left, top = geo.pad_xy
    h, w = geo.resized_size
    return F.interpolate(up[:, :, top:top+h, left:left+w], size=geo.original_size,
                         mode="bilinear", align_corners=False)[0]


def small_owners(sample):
    """Zero denotes unassigned; positive values index a uniquely covered, <5% GT box."""
    truth = sample["original_mask"].numpy()
    h, w = truth.shape
    boxes = np.rint(sample["original_boxes"].numpy()).astype(np.int32)
    labels = sample["original_labels"].numpy()
    owner = np.zeros(truth.shape, dtype=np.int16)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        small = [i for i in indices if (boxes[i,2] - boxes[i,0]) *
                 (boxes[i,3] - boxes[i,1]) < .05*h*w]
        if not small:
            continue
        cover = np.zeros(truth.shape, dtype=np.uint16)
        for i in indices:
            x,y,r,b = boxes[i]
            cover[y:b, x:r] += 1
        valid = (truth == label) & (cover == 1)
        for i in small:
            x,y,r,b = boxes[i]
            view = owner[y:b, x:r]
            view[valid[y:b, x:r]] = i+1
    return owner


def obtain_batches(model, loader, device):
    decoder = model.heads.segmentation
    stored = []
    hook = decoder.classifier.register_forward_pre_hook(lambda module, args: stored.append(args[0]))
    try:
        for images, _, geos, samples in loader:
            logits = decoder(model.backbone(images.to(device).float()))
            assert len(stored) == 1
            yield stored.pop(), logits, geos, samples
    finally:
        hook.remove()


def matched_pixels(sample, raw, geo):
    truth = sample["original_mask"].numpy().ravel()
    owner = small_owners(sample).ravel()
    if not owner.any():
        return []
    scores = restored(raw, geo)
    fg_score, fg_index = scores[1:].max(0)
    best = fg_index.add(1).cpu().numpy().ravel()
    margin = (scores[0]-fg_score).cpu().numpy().ravel()
    # Both cases and controls were assigned background before any edit.
    missed = (owner > 0) & (margin >= 0) & (best == truth)
    controls = (truth == 0) & (margin >= 0)
    strata = np.searchsorted(MARGIN_EDGES, margin, side="right")
    seed = int.from_bytes(hashlib.sha256(sample["image_id"].encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    pairs = []
    for cls in np.unique(truth[missed]):
        pos = []
        for obj in np.unique(owner[missed & (truth==cls)]):
            eligible = np.flatnonzero(missed & (owner==obj))
            pos.extend(rng.choice(eligible, min(8,len(eligible)), replace=False).tolist())
        pos = rng.choice(pos, min(16,len(pos)), replace=False)
        for b in np.unique(strata[pos]):
            inside = pos[strata[pos]==b]
            neg = np.flatnonzero(controls & (best==cls) & (strata==b))
            n = min(len(inside),len(neg))
            if n:
                pairs.append((int(cls),rng.choice(inside,n,replace=False),rng.choice(neg,n,replace=False)))
    return pairs


def fit(model, loader, device):
    classifier = model.heads.segmentation.classifier
    channels = classifier.in_channels
    counts = np.zeros(21, dtype=np.int64)
    sums = np.zeros((2,21,channels), dtype=np.float64)
    squares = np.zeros_like(sums)
    contributing = 0
    ids = []
    for step,(features,logits,geos,samples) in enumerate(obtain_batches(model,loader,device)):
        for f,z,geo,s in zip(features,logits,geos,samples):
            pairs = matched_pixels(s,z,geo)
            ids.append(s["image_id"])
            if not pairs:
                continue
            contributing += 1
            locations = np.concatenate([p for _,pos,neg in pairs for p in (pos,neg)])
            # Interpolate in chunks to avoid allocating 128 full canvas channels on the GPU.
            indices = torch.as_tensor(locations, device=f.device)
            chunks = [restored(chunk,geo).reshape(len(chunk),-1).index_select(1,indices).T.cpu()
                      for chunk in f.split(16)]
            rows = torch.cat(chunks,dim=1).numpy().astype(np.float64)
            offset = 0
            for cls,pos,neg in pairs:
                n = len(pos)
                counts[cls] += n
                groups = rows[offset:offset+2*n].reshape(2,n,channels)
                sums[:,cls] += groups.sum(1)
                squares[:,cls] += np.square(groups).sum(1)
                offset += 2*n
            assert offset == len(rows)
        if step % 16 == 0:
            print("SEG10_FIT", len(ids), int(counts.sum()), flush=True)
    eligible = counts > 0
    if not eligible.any():
        raise ValueError("No matching foreground/background pixel pairs in training A")
    # Pool equally across supported classes, within each class equally across sampled pixels.
    mu = (sums[:,eligible] / counts[eligible,None]).mean(1)
    sq = (squares[:,eligible] / counts[eligible,None]).mean(1)
    var = np.maximum(0., sq - mu**2).mean(0)
    ridge = max(1e-8, .25*var.mean())
    direction = (mu[1]-mu[0])/(var+ridge)
    norm = np.linalg.norm(direction)
    assert np.isfinite(norm) and norm > 0
    unit = torch.from_numpy(direction/norm).float()
    diag = dict(ids=ids, n_images_with_pairs=contributing, pairs_per_class=counts.tolist(),
                pairs_total=int(counts.sum()), margin_bin_edges=MARGIN_EDGES, variance_ridge=float(ridge),
                matching="Same image, best foreground class and BG-minus-FG margin stratum; at most 8 cases per box and 16 per image/class. Equal class weighting.")
    patches = {"identity": {}}
    for name in NAMES[1:]:
        bias = torch.zeros_like(classifier.bias,device="cpu")
        patch = {PARAM+"bias":bias}
        if name == "bias_minus050":
            bias[0] = -.50
        else:
            fraction = .01 if name=="direction_001" else .02
            dw = unit * (fraction*classifier.weight[0].detach().cpu().norm())
            weight = torch.zeros_like(classifier.weight,device="cpu")
            weight[0,:,0,0] = dw
            bias[0] = -torch.dot(dw,torch.from_numpy(mu[1]).float())
            patch[PARAM+"weight"] = weight
        patches[name] = patch
    return patches,diag


def summarize(conf, small):
    totals = small.sum(1)
    union = conf.sum(1)+conf.sum(0)-np.diag(conf)
    result = {}
    for key,excluded in (("all",[]), ("without_pottedplant",[PLANT])):
        classes = np.array([i for i in range(1,21) if i not in excluded])
        supported = classes[totals[classes]>0]
        iou_classes = np.array([i for i in range(21) if i not in excluded and union[i]>0])
        assert len(supported) and conf[0].sum()>0
        result[key] = dict(miou=float((np.diag(conf)[iou_classes]/union[iou_classes]).mean()),
                           small_class_macro_bg=float((small[supported,0]/totals[supported]).mean()),
                           small_fg_to_bg=int(small[classes,0].sum()), small_fg_pixels=int(totals[classes].sum()),
                           small_supported=supported.tolist(), bg_to_fg=int(conf[0,classes].sum()),
                           true_bg=int(conf[0].sum()), bg_fpr=float(conf[0,classes].sum()/conf[0].sum()))
    result["confusion"] = conf.tolist()
    result["small_confusion"] = small.tolist()
    return result


def score(model, loader, patches, device):
    conf = {k:np.zeros((2,21,21),dtype=np.int64) for k in NAMES}
    head = model.heads.segmentation.classifier
    layers = {}
    for name,p in patches.items():
        if name=="identity":
            continue
        w,b = head.weight,head.bias
        if PARAM+"weight" in p:
            w=w+p[PARAM+"weight"].to(device)
        b=b+p[PARAM+"bias"].to(device)
        layers[name]=(w,b)
    ids = []
    for step,(features,native,geos,samples) in enumerate(obtain_batches(model,loader,device)):
        owners = [small_owners(s)>0 for s in samples]
        for name in NAMES:
            # Evaluate the physical edited convolution, retaining all native foreground rows.
            z = native if name=="identity" else F.conv2d(features,*layers[name])
            predictions = model.heads.segmentation.predict(z,geos)
            for s,pred,small in zip(samples,predictions,owners):
                pred = pred.cpu().numpy()
                truth = s["original_mask"].numpy()
                idx = truth.astype(np.int32)*21 + pred
                for j,mask in enumerate((truth!=255,small)):
                    conf[name][j] += np.bincount(idx[mask],minlength=441).reshape(21,21)
        ids.extend(s["image_id"] for s in samples)
        if step%16==0:
            print("SEG10_B",len(ids),flush=True)
    return {k:summarize(*v) for k,v in conf.items()},ids


@torch.inference_mode()
def run(model, loader_a, loader_b, device, out):
    assert not model.training
    patches,fit_diag = fit(model,loader_a,device)
    scores,b_ids = score(model,loader_b,patches,device)
    a_ids = fit_diag["ids"]
    assert len(set(a_ids))==len(a_ids) and len(set(b_ids))==len(b_ids) and not set(a_ids)&set(b_ids)
    assert all(hashlib.sha256(i.encode()).digest()[0]%2==0 for i in a_ids)
    assert all(hashlib.sha256(i.encode()).digest()[0]%2==1 for i in b_ids)
    base = scores["identity"]["all"]
    passing = []
    for name in NAMES[1:]:
        current=scores[name]["all"]
        if (current["small_class_macro_bg"] < base["small_class_macro_bg"]
                and current["miou"] > base["miou"] and current["bg_to_fg"] <= base["bg_to_fg"]):
            passing.append(name)
    # Frobenius norm across all changed tensors is the predeclared tie-break.
    def rank(name):
        norm=sum(float(t.double().square().sum()) for t in patches[name].values())
        return scores[name]["all"]["miou"],-norm
    selected = max(passing,key=rank) if passing else "identity"
    diagnostic = selected if passing else max(("direction_001","direction_002"),key=rank)
    report = dict(selected=selected,diagnostic=diagnostic,accepted=bool(passing),passing=passing,
                  fit=fit_diag,b_ids=b_ids,scores=scores,
                  nonplant="For mIoU drop plant from class mean, retain its pixels in confusion. For small-object macro drop plant; for BG FPR count false nonplant foreground among all true background.",
                  selector="B small-object class-macro BG rate strictly down, mIoU strictly up, BG FP not up. Max mIoU then smaller patch L2. If rejected, diagnostic-only highest-B-mIoU feature direction uses the same tie-break.")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    (out/"seg_selection.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    torch.save(patches,out/"seg_patches.pt")
    print("SEG10_LOCK",selected,diagnostic,flush=True)
    return report,patches
