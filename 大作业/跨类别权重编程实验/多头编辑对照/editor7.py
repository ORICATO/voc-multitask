"""Training-set moment edits of existing VOC prediction heads (no optimization steps)."""
import torch
import torch.nn.functional as F

from voc_heads.assignment import STRIDES, assign_points, make_points, valid_points

GRID = ("identity", "bias_half", "bias_full", "direction_half", "direction_full",
        "combined_half", "combined_full")
CLS = "heads.classification.classifier."
SEG = "heads.segmentation.classifier."
DET = "heads.detection.scales"
# Ordered by magnitude so an exact tie favors the smallest change.
CLS_SHIFTS = (0., .5, -.5, 1., -1., 2., -2.)
SEG_SHIFTS = (0., .35, -.35, .7, -.7)


def classification_basis(model, features, logits, labels):
    features = features.double()
    logits = logits.double()
    source = model.heads.classification.classifier.weight.detach().cpu().double()
    bias = torch.zeros_like(source[:, 0])
    direction = torch.zeros_like(source)
    offsets = torch.zeros_like(bias)
    stats = []
    for c in range(source.shape[0]):
        pos = labels[:, c] == 1
        neg = labels[:, c] == -1
        p, n = int(pos.sum()), int(neg.sum())
        z = logits[:, c]
        scores = []
        for shift in CLS_SHIFTS:
            pred = z + shift >= 0
            tp, fp, fn = int((pos & pred).sum()), int((neg & pred).sum()), int((pos & ~pred).sum())
            scores.append(2 * tp / max(1, 2 * tp + fp + fn))
        stat = dict(positive=p, negative=n, fp=int((neg & (z>=0)).sum()),
                    fn=int((pos & (z<0)).sum()), raw_f1=scores[0], candidate_f1=scores)
        stats.append(stat)
        if p < 6 or n < 6:
            continue
        shrink = p / (p + 12.)
        bias[c] = CLS_SHIFTS[scores.index(max(scores))] * shrink
        # Contrast lower-scoring positives with the same number of highest-scoring
        # negatives. Hard-example support is chosen using training labels only.
        count = min(p, n, max(6, (p+2)//3))
        pos_features, neg_features = features[pos], features[neg]
        hard_pos = pos_features[z[pos].argsort(stable=True)[:count]]
        hard_neg = neg_features[z[neg].argsort(descending=True, stable=True)[:count]]
        diff = hard_pos.mean(0) - hard_neg.mean(0)
        # Limit the size of the new row and its variation on training negatives.
        norm = diff.norm().clamp_min(1e-12)
        scale = (source[c].norm() * .10 / norm).item()
        proj = neg_features @ diff
        scale = min(scale, float(.75 / proj.std(unbiased=False).clamp_min(1e-12)))
        direction[c] = diff * (shrink * scale)
        offsets[c] = -(neg_features.mean(0) @ direction[c])
    return bias.float(), direction.float(), offsets.float(), stats


def segmentation_counts(output, masks, stats, batch_start):
    # Evaluate a 4x4 subsample of the decoder grid. Cycle the offset over
    # batches, sampling the nearest canvas mask at the decoder cell center.
    h, w = output.shape[-2:]
    truth = F.interpolate(masks[:,None].float(), size=(h,w), mode="nearest-exact")[:,0].long()
    off = (batch_start // max(1,len(masks))) % 16
    truth = truth[:,off//4::4,off%4::4].reshape(-1)
    z = output[:,:,off//4::4,off%4::4].permute(0,2,3,1).reshape(-1,21)
    valid = truth != 255
    truth, z = truth[valid], z[valid]
    if not len(truth):
        return
    top, idx = z.topk(2,dim=1)
    stats["conf"] += torch.bincount(21*truth+idx[:,0], minlength=441).reshape(21,21)
    classes = torch.arange(1,21,device=z.device)
    other = torch.where(idx[:,0,None] == classes[None], top[:,1,None], top[:,0,None])
    margin = z[:,1:] - other
    target = truth[:,None] == classes
    stats["freq"] += target.sum(0)
    for j,d in enumerate(SEG_SHIFTS):
        # Ties are rare; the protocol diagnostic conf uses native argmax order below.
        pred = margin+d > 0
        stats["tp"][j] += (pred & target).sum(0)
        stats["fp"][j] += (pred & ~target).sum(0)


def detection_samples(model, outputs, targets, geometry, ratios):
    shapes = [o.distances.shape[-2:] for o in outputs]
    device = outputs[0].distances.device
    points, strides = make_points(shapes, device)
    d = torch.cat([o.distances.flatten(2).transpose(1,2) for o in outputs],dim=1)
    cls = torch.cat([o.class_logits.flatten(2).transpose(1,2) for o in outputs],dim=1)
    center = torch.cat([o.centerness_logits.flatten(1) for o in outputs],dim=1)
    for i,(target,geo) in enumerate(zip(targets,geometry)):
        boxes, labels = target["boxes"].to(device), target["labels"].to(device)
        match, target_d = assign_points(points,strides,valid_points(points,geo),boxes,labels,
                                        boundaries=model.heads.detection.boundaries)
        for obj in range(len(boxes)):
            idx = torch.where(match==obj)[0]
            if not idx.numel():
                continue
            quality = cls[i,idx,labels[obj]-1].sigmoid() * center[i,idx].sigmoid()
            loc = idx[quality.argmax()]
            stride = strides[loc]
            dst = d[i,loc] / stride
            # A multiplicative change k of the learned scale produces
            # softplus(k*raw). Estimate k-1 with a first-order expansion of perimeter.
            raw = dst + torch.log(-torch.expm1(-dst))
            derivative = (raw*raw.sigmoid()).sum()
            if derivative > .15 * dst.sum():
                relative = ((target_d[loc]/stride).sum()-dst.sum())/derivative
                ratios[STRIDES.index(int(stride))].append(float(relative.clamp(-.3,.3)))


@torch.inference_mode()
def fit(model, loader, device):
    all_x, all_z, all_y, ids = [], [], [], []
    layer = model.heads.classification.classifier
    hook = layer.register_forward_pre_hook(lambda module,args: all_x.append(args[0].detach().cpu()))
    freq = torch.zeros(20, device=device,dtype=torch.int64)
    stats = dict(conf=torch.zeros((21,21),device=device,dtype=torch.int64),freq=freq,
                 tp=freq.new_zeros(len(SEG_SHIFTS),20),fp=freq.new_zeros(len(SEG_SHIFTS),20))
    ratios = [[] for _ in STRIDES]
    try:
        for images,targets,geometry,samples in loader:
            start = len(ids)
            ids.extend(s["image_id"] for s in samples)
            outputs = model(images.to(device).float(),geometry)
            all_z.append(outputs["classification"].detach().cpu())
            all_y.append(torch.stack([t["class_labels"] for t in targets]).cpu())
            masks = torch.stack([t["mask"] for t in targets]).to(device)
            segmentation_counts(outputs["segmentation"], masks, stats, start)
            detection_samples(model, outputs["detection"], targets, geometry, ratios)
            if start == 0 or len(ids) % 128 == 0:
                print("CALIBRATION", len(ids), flush=True)
    finally:
        hook.remove()
    assert len(set(ids)) == len(ids) and len(ids)>0
    cb,cw,cc,cls_stats = classification_basis(model,torch.cat(all_x),torch.cat(all_z),torch.cat(all_y))
    stats = {k:v.cpu() for k,v in stats.items()}
    iou = stats["tp"].double()/(stats["freq"][None]+stats["fp"]).clamp_min(1)
    sb = torch.zeros(21)
    for c in range(20):
        if stats["freq"][c] >= 100:
            sb[c+1] = SEG_SHIFTS[int(iou[:,c].argmax())]
    median, gains = [], []
    for r in ratios:
        med = float(torch.tensor(r).median()) if r else 0.
        median.append(med)
        gains.append(min(.06,max(-.06,med))*len(r)/(len(r)+30))
    det_delta = model.heads.detection.scales.detach().cpu()*torch.tensor(gains)
    basis = dict(c_bias=cb,c_weight=cw,c_center=cc,s_bias=sb,d_scales=det_delta)
    diag = dict(n_train=len(ids),train_ids=ids,cls_shift_grid=CLS_SHIFTS,seg_shift_grid=SEG_SHIFTS,
                cls_per_class=cls_stats,cls_shifts=cb.tolist(),cls_direction_norm=cw.norm(dim=1).tolist(),
                seg_confusion_rows_truth=stats["conf"].tolist(),seg_foreground_iou_by_bias=iou.tolist(),
                seg_pixel_count=stats["freq"].tolist(),seg_bias=sb.tolist(),
                detection_objects_by_level=[len(r) for r in ratios],
                detection_median_scale_correction=median,detection_applied_relative_scale=gains,
                description="Classification hard-positive/negative pooled C5 directions with negative-centering and bounded norms. Bounded classifier shifts chosen by training F1; foreground segmentation biases chosen by one-v-rest training IoU on sampled nonvoid pixels. FCOS scales from per-object LTRB perimeter residual at highest-quality assigned training point.")
    return basis,diag


def make_delta(model,basis,candidate):
    if candidate not in GRID:
        raise ValueError(candidate)
    if candidate == "identity":
        return {}
    family,strength = candidate.split("_")
    scale = .5 if strength=="half" else 1.
    delta = {}
    if family in ("direction","combined"):
        delta[CLS+"weight"] = basis["c_weight"]
        delta[CLS+"bias"] = basis["c_center"]
        delta[DET] = basis["d_scales"]
    if family in ("bias","combined"):
        delta[CLS+"bias"] = delta.get(CLS+"bias",0.) + basis["c_bias"]
        delta[SEG+"bias"] = basis["s_bias"]
    params = dict(model.named_parameters())
    result={}
    for k,v in delta.items():
        assert k in params and params[k].shape==v.shape and torch.isfinite(v).all()
        result[k]=v.detach().cpu().float()*scale
    return result 
