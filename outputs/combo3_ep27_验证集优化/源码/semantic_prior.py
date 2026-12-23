"""Use the strongest foreground evidence to gate segmentation classes and adjust hard backgrounds."""
import time

import numpy as np
import torch

from cache_raw import setup
from evaluation import CACHE, OUT, mask_scores, save_csv, validation_groups
from fusion import cached_rows, val_ids
from segment_screen import context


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


def parameters():
    return [(kind,strength,boost,bg)
            for kind in ("all","union","support","agreement","area","area_vote","mix","balanced")
            for strength in (6.,10.,14.)
            for boost,bg in ((1.,-.8),(1.6,-1.5),(2.3,-1.),(1.,-2.25))]


def adjust(ctx,spec):
    kind, strength, boost, bg = spec
    out = ctx.restored.clone()
    out[1:] -= strength*build_prior(ctx)[kind][:,None,None]
    out += boost*ctx.box_boost
    out[0] += bg
    return out.argmax(0).to(torch.uint8)


@torch.inference_mode()
def screen(size):
    settings = parameters()
    groups = validation_groups(val_ids())
    matrices = np.empty((315,len(settings),21,21),dtype=np.int64)
    begin = time.monotonic()
    for i, row in enumerate(cached_rows(size)):
        ctx = context(row)
        p = build_prior(ctx)
        labels = torch.as_tensor(row["gt_mask"],device="cuda",dtype=torch.int32).flatten()
        valid = torch.where(labels != 255)[0]
        codes = 21*labels[valid]
        for j in range(0,len(settings),8):
            chunk = settings[j:j+8]
            masks = []
            for kind,strength,boost,bg in chunk:
                scores = ctx.restored.clone()
                scores[1:] -= strength*p[kind][:,None,None]
                scores += boost*ctx.box_boost
                scores[0] += bg
                masks.append(scores.argmax(0).flatten()[valid].int())
            offsets = torch.arange(len(chunk),device="cuda",dtype=torch.int32)[:,None]*441
            indices = (torch.stack(masks)+codes[None]+offsets).flatten()
            matrices[i,j:j+len(chunk)] = np.bincount(indices.cpu().numpy(),minlength=len(chunk)*441).reshape(-1,21,21)
    np.save(CACHE / f"prior_{size}.npy",matrices)
    scores = {g:mask_scores(matrices[ix].sum(0))[0] for g,ix in groups.items()}
    records = [{"size":size,"index":j,"kind":s[0],"penalty":s[1],"boost":s[2],"background":s[3],
                **{g:float(val[j]) for g,val in scores.items()}} for j,s in enumerate(settings)]
    print(size,round(time.monotonic()-begin,1),"s",max(records,key=lambda r:r["all"]),flush=True)
    return records


if __name__=="__main__":
    setup()
    rows = []
    for size in (608,576,512,544,480):
        rows += screen(size)
        save_csv(OUT / "segmentation_consensus.csv",rows)
