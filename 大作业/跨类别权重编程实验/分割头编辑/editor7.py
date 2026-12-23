"""Frozen no-gradient segmentation-head edits for foreground/background confusion."""
import torch
import torch.nn.functional as F

CONST = {"background_minus020": .20, "background_minus040": .40,
         "background_minus070": .70, "background_minus100": 1.0}
GRID = ("identity", *CONST, "foreground_exchange", "background_direction040")
LAYER = "heads.segmentation.classifier."


@torch.inference_mode()
def fit(model, loader, device):
    """Use labelled training images only, with the original frozen model in eval mode."""
    head = model.heads.segmentation.classifier
    conf = torch.zeros((21,21), device=device, dtype=torch.int64)
    count = torch.zeros(2, dtype=torch.int64, device=device)
    sums = torch.zeros((2,head.in_channels), device=device, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    activations = []
    hook = head.register_forward_pre_hook(lambda module,args: activations.append(args[0].detach()))
    train_ids = []
    try:
        for step,(images,targets,geometry,samples) in enumerate(loader):
            images = images.to(device).float()
            output = model(images, geometry)["segmentation"].float()
            assert len(activations)==1
            feature = activations.pop()
            masks = torch.stack([t["mask"] for t in targets]).to(device)
            truth = F.interpolate(masks[:,None].float(), size=output.shape[-2:], mode="nearest-exact")[:,0].long()
            # Rotate a systematic 1-in-16 sample of coarse pixel centers across batches.
            oy, ox = divmod(step % 16,4)
            truth = truth[:,oy::4,ox::4].reshape(-1)
            z = output[:,:,oy::4,ox::4].permute(0,2,3,1).reshape(-1,21)
            x = feature[:,:,oy::4,ox::4].permute(0,2,3,1).reshape(-1,head.in_channels)
            valid = truth != 255
            truth,z,x = truth[valid],z[valid],x[valid]
            conf += torch.bincount(21*truth+z.argmax(1),minlength=441).reshape(21,21)
            # Compare foreground and background at similar model margins. No GT at deployment.
            margin = z[:,0] - z[:,1:].amax(1)
            ambiguous = margin.abs() <= 2.
            for i,mask in enumerate((truth==0,truth>0)):
                rows = x[ambiguous & mask].double()
                count[i] += len(rows)
                sums[i] += rows.sum(0)
                squares[i] += rows.square().sum(0)
            train_ids.extend(s["image_id"] for s in samples)
            if step % 16 == 0:
                print("SEG_CALIBRATION",len(train_ids),flush=True)
    finally:
        hook.remove()
    assert len(set(train_ids))==len(train_ids)>0
    conf=conf.cpu()
    missed, extra = conf[1:,0].double(), conf[0,1:].double()
    # Shrink ratios with little training support, calibrate only undercalled classes.
    support = missed+extra
    class_offset = (.45 * ((missed+32)/(extra+32)).log()).clamp(0, .8) * (support/(support+400))
    count=count.cpu()
    denom=count.double().clamp_min(1)[:,None]
    means=sums.cpu()/denom
    var=(squares.cpu()/denom - means.square()).clamp_min(0)
    # Shared 1x1 background kernel moves toward true background features and away
    # from true foreground features at the observed decision boundary.
    v = var.mean(0)
    ridge = (.25*v.mean()).clamp_min(1e-8)
    direction=(means[0]-means[1])/(v+ridge)
    if int(count.min()) >= 200:
        weight_norm = head.weight[0].detach().cpu().double().norm()
        scale = .06*weight_norm/direction.norm().clamp_min(1e-12)
        # Bound the predicted standard deviation under the pooled diagonal variance.
        cap = .35 / (direction.square()*v).sum().sqrt().clamp_min(1e-12)
        dw = direction * torch.minimum(scale,cap)
    else:
        dw = torch.zeros_like(direction)
    centering = -float(dw @ means.mean(0))
    basis = {"class_offset":class_offset.float(), "bg_weight":dw.float(),"center":centering}
    diag = dict(n_train=len(train_ids), train_ids=train_ids, seg_confusion_rows_truth=conf.tolist(),
                missed_to_bg_by_class=missed.long().tolist(), background_as_class=extra.long().tolist(),
                foreground_offset_by_class=class_offset.tolist(), ambiguous_count_bg_fg=count.tolist(),
                bg_direction_norm=float(dw.norm()), bg_centering_intercept=centering,
                sampling="Stride-4 decoder grid, cycling the 16 grid offsets, nearest-exact resized training truth. Ignores void.",
                grid=list(GRID), frozen_heads=["classification","detection","backbone"])
    return basis,diag


def make_delta(model,basis,candidate):
    if candidate not in GRID:
        raise ValueError(candidate)
    if candidate == "identity":
        return {}
    head = model.heads.segmentation.classifier
    b = torch.zeros_like(head.bias.detach(),device="cpu")
    patch = {LAYER+"bias":b}
    if candidate in CONST:
        b[0] = -CONST[candidate]
    elif candidate == "foreground_exchange":
        b[1:] = basis["class_offset"]
    else:
        w=torch.zeros_like(head.weight.detach(),device="cpu")
        w[0,:,0,0]=basis["bg_weight"]
        b[0]=-.4+basis["center"]
        patch[LAYER+"weight"]=w
    assert all(torch.isfinite(v).all() for v in patch.values())
    return patch
