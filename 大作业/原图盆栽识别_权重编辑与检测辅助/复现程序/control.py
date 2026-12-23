"""Fixed eight-column rule, specified before seeing the development scores."""
import torch


def propose(model, stage, stats):
    key = {"C5": "backbone.stages.3.blocks.2.mlp.fc2.weight",
           "C4": "backbone.stages.2.blocks.26.mlp.fc2.weight"}[stage]
    original = model.state_dict()[key].detach().cpu().double()
    pos, bg, neg = [torch.as_tensor(stats[k], dtype=torch.float64) for k in ("pos", "bg", "neg")]
    background = torch.cat((bg, neg))
    spread = background.std(dim=0).clamp_min(0.01)
    contrast = pos.mean(0) - torch.maximum(bg.mean(0), neg.mean(0))
    columns = torch.topk(contrast / spread, 8).indices
    sensitivity = 1.0 / spread[columns]
    sensitivity /= (sensitivity @ contrast[columns]).clamp_min(1e-4)
    if stage == "C5":
        w = model.heads.classification.classifier.weight[15].detach().cpu().double()
        direction = w / w.square().sum()
        strengths = (1, 4, 12, 32)
    else:
        direction = torch.as_tensor(stats["out_pos"], dtype=torch.float64).mean(0)
        direction -= torch.as_tensor(stats["out_bg"], dtype=torch.float64).mean(0)
        strengths = (0.25, 0.5, 1, 2)
    change = direction[:, None] * sensitivity[None, :]
    ceiling = original[:, columns].norm() * 8
    result = {}
    for strength in strengths:
        delta = change * strength
        delta *= min(1.0, float(ceiling / delta.norm().clamp_min(1e-12)))
        edited = original.clone()
        edited[:, columns] += delta
        result[f"fixed_{strength:g}"] = {key: edited.float()}
    return result
