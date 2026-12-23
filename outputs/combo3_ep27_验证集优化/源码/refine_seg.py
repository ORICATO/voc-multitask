"""Vary class confidence, penalty, background and geometric support, at fixed scale."""
import argparse
import time

import numpy as np
import torch

from cache_raw import setup
from evaluation import CACHE, OUT, mask_scores, save_csv, save_json, validation_groups
from fusion import cached_rows, val_ids
from segment_screen import context


def specs():
    choices = []
    for penalty in (5., 8., 12., 18., 30.):
        for box in (1., 1.8, 2.8, 4.):
            for bg in (0., -.75, -1.5):
                choices.append((penalty, box, bg, "all"))
    for kind in ("stock", "exp", "balanced", "image", "soft", "agree"):
        for penalty in (5., 10., 20.):
            for bg in (0., -1.):
                choices.append((penalty, 2., bg, kind))
    return choices


def penalties(ctx):
    p, score = ctx.p, ctx.det_max
    maximum = torch.maximum(p, score)
    supported = ctx.per_class_max(ctx.scores * (.5+.5*torch.sqrt((4*ctx.support).clamp(max=1))))
    return {"all":(1.-maximum).square(), "stock":ctx.image_penalty, "exp":(1.-maximum)**3,
            "balanced":(1.-torch.maximum(p, score*1.25).clamp(max=1)).square(),
            "image":(1.-p).square(), "soft":(1.-torch.maximum(p,supported)).square(),
            "agree":((1.-p)*(1.-score)).square()}


def predict_mask(ctx, spec):
    strength, boost, bg, kind = spec
    scores = ctx.restored.clone()
    scores[1:] -= strength * penalties(ctx)[kind][:,None,None]
    scores += boost*ctx.box_boost
    scores[0] += bg
    return scores.argmax(0).to(torch.uint8)


@torch.inference_mode()
def screen(size):
    settings = specs()
    groups = validation_groups(val_ids())
    matrices = np.empty((315,len(settings),21,21),dtype=np.int64)
    t = time.monotonic()
    for i, row in enumerate(cached_rows(size)):
        ctx = context(row)
        p = penalties(ctx)
        labels = torch.as_tensor(row["gt_mask"],device="cuda",dtype=torch.int32).flatten()
        valid = torch.where(labels != 255)[0]
        codes = 21*labels[valid]
        for j in range(0,len(settings),8):
            chunk = settings[j:j+8]
            masks = []
            for strength,boost,bg,kind in chunk:
                scores = ctx.restored.clone()
                scores[1:] -= strength*p[kind][:,None,None]
                scores += boost*ctx.box_boost
                scores[0] += bg
                masks.append(scores.argmax(0).flatten()[valid].int())
            offsets = torch.arange(len(chunk),device="cuda",dtype=torch.int32)[:,None]*441
            indices = (torch.stack(masks)+codes[None]+offsets).flatten()
            matrices[i,j:j+len(chunk)] = np.bincount(indices.cpu().numpy(),minlength=len(chunk)*441).reshape(-1,21,21)
        if (i+1)%150 == 0:
            print(f"{size} {i+1}/315 ({time.monotonic()-t:.1f}s)",flush=True)
    np.save(CACHE / f"refine_{size}.npy",matrices)
    scores = {g:mask_scores(matrices[ix].sum(0))[0] for g,ix in groups.items()}
    records = [{"size":size,"index":j,"penalty":s[0],"boost":s[1],"background":s[2],"kind":s[3],
                **{g:float(val[j]) for g,val in scores.items()}} for j,s in enumerate(settings)]
    print("best dev",max(records,key=lambda r:r["dev"]),"best all",max(records,key=lambda r:r["all"]),flush=True)
    return records


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes",nargs="+",type=int,default=[512,480,544,608,576])
    args = parser.parse_args()
    rows = []
    for size in args.sizes:
        rows += screen(size)
        save_csv(OUT / "segmentation_refinement.csv",rows)
