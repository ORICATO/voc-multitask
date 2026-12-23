"""Training-only, two-channel replacement in the final C5 MLP, before spatial averaging."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import VOCMultiTask, collate
from diagnose import regions


PREFIX = "backbone.stages.3.blocks.2.mlp."


def _examples(model, cfg, data, ids, device):
    head = model.heads.classification.classifier
    block = model.backbone.stages[3].blocks[-1]
    saved = {}
    def remember(name):
        def capture(module, args):
            saved[name] = args[0]
        return capture
    h1 = block.mlp.fc1.register_forward_pre_hook(remember("input"))
    h2 = block.mlp.fc2.register_forward_pre_hook(remember("hidden"))
    energy = torch.zeros(block.mlp.fc1.out_features, device=device)
    samples_out = []
    dataset = VOCMultiTask(data, ids, train=False, canvas=cfg["canvas"])
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    try:
        for images, _, _, samples in loader:
            c5 = model.backbone(images.to(device))[-1]
            inputs = saved["input"]
            hidden = saved["hidden"]
            assert inputs.shape == c5.permute(0, 2, 3, 1).shape
            assert hidden.shape[-1] == block.mlp.fc2.in_features
            energy += hidden.square().mean((1,2)).sum(0)
            for i, sample in enumerate(samples):
                y = int(sample["class_labels"][15])
                if y == 0:
                    continue
                v, roi = regions(sample, *c5.shape[-2:],device)
                keep = v > 0
                fv, fr = v[keep].cpu(),roi[keep].cpu()
                if y==1 and not (0 < fr.sum() < fv.sum()):
                    continue
                x = inputs[i][keep].cpu()
                teacher = (torch.einsum("chw,c->hw", c5[i], head.weight[15]) + head.bias[15])[keep].cpu()
                boxes = sample["boxes"][sample["labels"]==16]
                height, width = sample["geometry"].resized_size
                small = bool(y == 1 and len(boxes) and
                             (boxes[:,2:]-boxes[:,:2]).prod(1).max().item()/(height*width)<.05)
                samples_out.append((x,teacher,fv,fr,y,small))
    finally:
        h1.remove()
        h2.remove()
    # The outgoing column norm times post-GRN activation RMS estimates the
    # typical vector contribution removed when this existing neuron is reused.
    impact = block.mlp.fc2.weight.detach().norm(dim=0) * (energy/len(ids)).sqrt()
    channels = impact.argsort(stable=True)[:2].cpu()
    return samples_out,channels


def _fit(examples):
    """Approximate the original local readout and a separate foreground-vs-negative score."""
    features, values, mass = [], [], []
    for x, teacher, valid, region, y, small in examples:
        n = len(x)
        grid = torch.linspace(0,n-1,min(n,28)).long()
        hard = teacher.topk(min(n,8)).indices
        inside = region.topk(min(n,12)).indices if y==1 else grid[:0]
        idx = torch.cat((grid,hard,inside)).unique()
        coverage = region[idx] / valid[idx]
        weight = valid[idx].clone()
        # Match image influence, then increase coverage of rare small-positive cells.
        weight /= weight.sum()
        if y == 1 and coverage.sum() > 0:
            weight += (2. if small else 1.) * coverage/coverage.sum()
        features.append(x[idx])
        values.append(torch.stack((teacher[idx],coverage),dim=1))
        mass.append(weight)
    x, y, m = torch.cat(features).double(), torch.cat(values).double(), torch.cat(mass).double()
    m /= m.sum()
    center, offset = m@x, m@y
    centered = x-center
    sd = (m@centered.square()).sqrt()
    sd = sd.clamp_min(.10*sd.median().clamp_min(1e-8))
    design = centered/sd
    gram = design.T @ (m[:,None]*design)
    gram.diagonal().add_(.60)
    slopes = torch.linalg.solve(gram, design.T @ (m[:,None]*(y-offset))) / sd[:,None]
    return slopes


def _prepare_detector(examples, x, bounds, w):
    """Scale with hard negative pixels. Each image contributes to the reference tail."""
    flat = x @ w
    per_image = [flat[a:b] for a,b in bounds]
    tails = torch.stack([torch.quantile(s[v>.5],.975) if (v>.5).any() else s.max()
                         for s,(_,_,v,_,y,_) in zip(per_image,examples) if y==-1])
    lower = torch.quantile(tails,.50)
    upper = torch.quantile(tails,.90)
    slopes = (upper-lower).clamp_min(.15*flat.std().clamp_min(1e-8))
    return (w/slopes).float(), float(-upper/slopes)


def _out_direction(model):
    """Unit gain in the plant logit with zero linear projection on the other 19 rows."""
    readout = model.heads.classification.classifier.weight.detach().cpu().double()
    gamma = getattr(model.backbone.stages[3].blocks[-1], "gamma",None)
    scale = torch.ones_like(readout[15]) if gamma is None else gamma.detach().cpu().double()
    projections = readout*scale[None,:]
    others = torch.cat((projections[:15],projections[16:]))
    target = projections[15] - (projections[15]@torch.linalg.pinv(others))@others
    denom = projections[15]@target
    if denom < 1e-8:
        raise ValueError("Degenerate target class projection")
    return (target/denom).float()


@torch.inference_mode()
def propose(model,cfg,data,train_cal_ids,device):
    if model.training or len(set(train_cal_ids)) != len(train_cal_ids):
        raise ValueError("Expected an evaluation model and unique calibration IDs")
    examples, channels = _examples(model,cfg,data,train_cal_ids,device)
    assert any(e[-1] for e in examples) and any(e[-2]==-1 for e in examples)
    state = model.state_dict()
    slopes = _fit(examples)
    x = torch.cat([e[0] for e in examples])
    bounds = []
    start = 0
    for e in examples:
        end = start+len(e[0])
        bounds.append((start,end)); start=end
    teacher_w, _ = _prepare_detector(examples,x,bounds,slopes[:,0].float())
    roi_w, _ = _prepare_detector(examples,x,bounds,slopes[:,1].float())
    projection = _out_direction(model)
    candidates = []
    lo, hi = channels.tolist()
    for name,w0 in (("teacher",teacher_w),("roi",roi_w),("paired",.5*(teacher_w+roi_w))):
        w,b = _prepare_detector(examples,x,bounds,w0)
        pre = x @ w + b
        # Two pre-existing GELUs implement a saturated response: negligible far
        # below the gate, roughly linear in the transition, bounded above.
        cap=3.
        signal = F.gelu(pre) - F.gelu(pre-cap)
        avg = torch.stack([(signal[a:b]*v).sum()/v.sum()
                           for (a,b),(_,_,v,_,_,_) in zip(bounds,examples)])
        neg = avg[torch.tensor([e[-2]==-1 for e in examples])]
        small = avg[torch.tensor([e[-1] for e in examples])]
        center = torch.quantile(neg,.90).item()
        separation = max(.025, float(small.median())-center)
        fixed = {PREFIX+k:state[PREFIX+k].detach().cpu().clone()
                 for k in ("fc1.weight","fc1.bias","grn.weight","grn.bias")}
        fixed[PREFIX+"fc1.weight"][lo] = w
        fixed[PREFIX+"fc1.weight"][hi] = w
        fixed[PREFIX+"fc1.bias"][lo] = b
        fixed[PREFIX+"fc1.bias"][hi] = b-cap
        # GRN's affine weight is zero only for the two substituted channels;
        # other channels retain their global cross-channel normalization.
        fixed[PREFIX+"grn.weight"][channels] = 0
        fixed[PREFIX+"grn.bias"][lo] = -center
        fixed[PREFIX+"grn.bias"][hi] = 0.
        for gain in (4.,12.):
            amount = min(gain/separation, 300.)
            outgoing = state[PREFIX+"fc2.weight"].detach().cpu().clone()
            outgoing[:,lo] = amount * projection
            outgoing[:,hi] = -amount * projection
            patch = {**fixed,PREFIX+"fc2.weight":outgoing}
            candidates.append((f"c5_local_{name}_gain{int(gain)}",patch))
        print("LOCAL_GATE",name,channels.tolist(),"negative_q90",center,
              "small_median",float(small.median()),"gain_scale",separation,flush=True)
    return candidates
