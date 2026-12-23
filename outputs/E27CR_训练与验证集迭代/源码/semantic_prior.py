import torch


def build_prior(ctx):
    p = ctx.p
    score = ctx.det_max
    conf = torch.maximum(p,score)
    class_area = (ctx.mask_share/.03).clamp(max=1).sqrt()
    mask_score = ctx.per_class_max(ctx.scores * (.25+.75*(ctx.support/.15).clamp(max=1).sqrt()))
    consensus = .2*p + .5*mask_score + .3*score
    return {
        "all": (1.-conf).square(),
        "union": ((1.-p)*(1.-score)).square(),
        "support": (1.-torch.maximum(p,mask_score)).square(),
        "agreement": (1.-consensus).square(),
        "area": (1.-torch.maximum(conf, class_area*.60)).square(),
        "area_vote": (1.-torch.maximum(consensus, class_area*.70)).square(),
        "mix": ((1.-conf)*(1.-mask_score)).clamp(0,1),
        "balanced": .5*(1.-conf).square()+.5*(1.-consensus).square(),
    }
