import torch


def penalties(ctx):
    p, score = ctx.p, ctx.det_max
    maximum = torch.maximum(p, score)
    supported = ctx.per_class_max(ctx.scores * (.5+.5*torch.sqrt((4*ctx.support).clamp(max=1))))
    return {"all":(1.-maximum).square(), "stock":ctx.image_penalty, "exp":(1.-maximum)**3,
            "balanced":(1.-torch.maximum(p, score*1.25).clamp(max=1)).square(),
            "image":(1.-p).square(), "soft":(1.-torch.maximum(p,supported)).square(),
            "agree":((1.-p)*(1.-score)).square()}
