"""Screen globally shared segmentation priors with a fixed native detector."""
import argparse
import time

import numpy as np
import torch

from cache_raw import setup, geo_from
from evaluation import CACHE, OUT, mask_scores, save_csv, save_json, validation_groups
from fusion import cached_rows, decode, val_ids
from voc_kd_inputs.overall_rules import prepare


def configs():
    rows = []
    for penalty in (0., .75, 1.5, 3., 5.):
        for box in (0., .8, 1.6, 2.8):
            rows.append((penalty, box, 0., 0.))
    for penalty,box in ((.75,.8), (1.5,1.6), (3.,1.6), (3.,2.8)):
        for bias in (-1., -.5, .5, 1.):
            rows.append((penalty, box, bias, 0.))
        for extra in (.5, 1., 2.):
            rows.append((penalty, box, 0., extra))
    return rows


def context(row):
    det = decode(row)
    item = {key: torch.as_tensor(det[key], device="cuda") for key in ("boxes", "labels", "scores")}
    item["class_probabilities"] = torch.as_tensor(row["p"], device="cuda")
    item["mask"] = torch.as_tensor(row["mask"], device="cuda")
    return prepare(item, torch.as_tensor(row["logits"], device="cuda"), geo_from(row))


def segment(ctx, spec):
    penalty, boost, bias, extra = spec
    logits = ctx.restored.clone()
    logits[1:] -= penalty * ctx.image_penalty[:, None, None]
    logits += boost * ctx.box_boost
    if bias:
        logits[0] += bias
    if extra:
        confidence = torch.minimum(ctx.p, ctx.det_max)
        logits[1:] += extra * confidence[:, None, None]
    return logits.argmax(0).to(torch.uint8)


@torch.inference_mode()
def screen(size):
    groups = validation_groups(val_ids())
    settings = configs()
    all_matrices = np.zeros((315, len(settings), 21, 21), dtype=np.int64)
    started = time.monotonic()
    for i, row in enumerate(cached_rows(size)):
        ctx = context(row)
        mask = torch.as_tensor(row["gt_mask"], device="cuda", dtype=torch.long)
        valid = mask != 255
        idx = torch.where(valid.ravel())[0]
        labels = mask.ravel()[idx] * 21
        for j in range(0, len(settings), 8):
            subset = settings[j:j+8]
            predictions = torch.stack([segment(ctx, spec).flatten()[idx] for spec in subset])
            offsets = torch.arange(len(subset), device="cuda")[:, None] * 441
            encoded = (offsets + labels[None] + predictions).flatten().to(torch.int32)
            counts = np.bincount(encoded.cpu().numpy(), minlength=len(subset)*441)
            all_matrices[i, j:j+len(subset)] = counts.reshape(-1,21,21)
        if (i + 1) % 100 == 0:
            print(f"{size}: {i+1}/315 images through {len(settings)} priors ({time.monotonic()-started:.1f}s)",flush=True)
    np.save(CACHE / f"seg_matrices_{size}.npy", all_matrices)
    score = {group: mask_scores(all_matrices[ix].sum(0))[0] for group, ix in groups.items()}
    records = [{"size": size, "index": j, "image_penalty":spec[0], "box_boost":spec[1],
                "background_bias":spec[2], "agreement":spec[3], **{group:float(v[j]) for group,v in score.items()}}
               for j,spec in enumerate(settings)]
    ref = np.load(CACHE / f"overview_{size}.npz")["mask_matrices"]
    assert np.array_equal(all_matrices[:,settings.index((.75,.8,0.,0.))], ref)
    print("best dev",max(records, key=lambda x:x["dev"]), "all",max(records,key=lambda x:x["all"]),flush=True)
    return records


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[512,480,544,608,576])
    args = parser.parse_args()
    rows = []
    for size in args.sizes:
        rows.extend(screen(size))
        save_csv(OUT / "segmentation_screen.csv", rows)
