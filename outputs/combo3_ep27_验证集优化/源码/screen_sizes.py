"""Screen each single scale independently, caching only image-level development evidence."""
import argparse
import numpy as np
import torch

from cache_raw import setup, geo_from
from evaluation import (OUT, CACHE, average_f1, ap_for_boxes, confusion, mask_scores, save_csv,
                        validation_groups)
from fusion import (cached_rows, classify, class_features, stack_features, decode, val_ids,
                    original_joint_scores)
from voc_kd_inputs.overall_rules import apply_seg, prepare


@torch.inference_mode()
def run(size):
    features, detections, gt, cls, masks, raw_masks = [], [], [], [], [], []
    for row in cached_rows(size):
        geo = geo_from(row)
        det = decode(row)
        values = {k: torch.as_tensor(det[k], device="cuda") for k in ("scores","labels","boxes")}
        ctx = prepare({**values, "class_probabilities":torch.as_tensor(row["p"], device="cuda"),
                       "mask":torch.as_tensor(row["mask"], device="cuda")},
                      torch.as_tensor(row["logits"], device="cuda"), geo)
        mask = apply_seg(ctx, "image_and_box").cpu().numpy()
        masks.append(confusion(mask, row["gt_mask"]))
        raw_masks.append(confusion(row["mask"], row["gt_mask"]))
        features.append(class_features(row,det))
        detections.append({**det,"scores":original_joint_scores(row,det)})
        gt.append({"boxes":row["gt_boxes"],"labels":row["gt_labels"]})
        cls.append(row["gt_cls"])
    info = stack_features(features)
    cls = np.stack(cls)
    present = classify(info,{})
    np.savez(CACHE / f"overview_{size}.npz", **info, truth=cls, mask_matrices=np.stack(masks))
    stats = []
    for group,idx in validation_groups(val_ids()).items():
        f1 = float(average_f1(present[idx],cls[idx]).mean())
        ap = float(ap_for_boxes([detections[i] for i in idx], [gt[i] for i in idx]).mean())
        m = mask_scores(np.stack(masks)[idx].sum(0))[0]
        native = mask_scores(np.stack(raw_masks)[idx].sum(0))[0]
        stats.append({"size":size,"group":group,"images":len(idx),"macro_f1":f1,"mAP50":ap,
                      "mIoU":float(m),"mean":float((f1+ap+m)/3),"native_mIoU":float(native)})
    print(stats[-1],flush=True)
    return stats


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[512,480,544,448,576,416,608])
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    rows = []
    for size in args.sizes:
        rows.extend(run(size))
        save_csv(OUT / f"scale_screen{args.suffix}.csv", rows)
