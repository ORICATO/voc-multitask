"""Frozen zero-based projections from official teacher heads to VOC."""

import numpy as np
import torch
import torch.nn.functional as F


VOC = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

IMAGE_GROUPS = (
    (404, 895), (444, 671),
    (*range(7, 25), *range(80, 101), *range(127, 147)),
    (472, 484, 510, 554, 576, 625, 724, 780, 814),
    (440, 720, 737, 898, 907), (654, 779, 874),
    (407, 436, 468, 511, 609, 627, 656, 661, 751, 817),
    tuple(range(281, 286)), (423, 559, 765), (345,), (532,),
    tuple(range(151, 269)), (339,), (665, 670), (981, 982, 983),
    (), (348,), (831,), (466, 547, 820), (664, 851),
)

SEG_GROUPS = (
    (90,), (127,), (), (76, 103), (98,), (80,), (20, 102), (),
    (19, 30, 75), (), (15,), (), (), (116,), (12,), (17, 125),
    (), (23,), (), (89, 141, 143),
)


def _validate(groups, limit):
    flat = [i for group in groups for i in group]
    if len(groups) != len(VOC) or len(flat) != len(set(flat)) or any(not 0 <= i < limit for i in flat):
        raise ValueError(f"Invalid or overlapping projection from {limit} source classes")


_validate(IMAGE_GROUPS, 1000)
_validate(SEG_GROUPS, 150)
ADE_TO_VOC = np.zeros(150, dtype=np.uint8)
for voc_id, group in enumerate(SEG_GROUPS, 1):
    ADE_TO_VOC[list(group)] = voc_id


def project_imagenet(probabilities):
    if probabilities.ndim != 2 or probabilities.shape[-1] != 1000:
        raise ValueError("Expected batch by 1000 ImageNet-1K probabilities")
    return torch.stack(
        [probabilities[:, group].sum(1) if group else probabilities.new_zeros(len(probabilities))
         for group in IMAGE_GROUPS],
        dim=1,
    )


def map_ade_mask(ade):
    if ade.ndim != 2 or ade.dtype.kind not in "ui" or np.any(ade < 0) or np.any(ade >= 150):
        raise ValueError("Expected a two-dimensional map of official ADE20K labels 0 through 149")
    return ADE_TO_VOC[ade]


def restore_segmentation(logits, original_hw):
    if logits.ndim != 3 or logits.shape[0] != 150:
        raise ValueError("Expected 150-channel SegFormer logits")
    restored = F.interpolate(
        logits[None].float(), size=original_hw, mode="bilinear", align_corners=False
    )[0]
    indexed = restored.argmax(0)
    voc = torch.as_tensor(ADE_TO_VOC, device=logits.device)[indexed]
    return indexed.to(torch.uint8), voc
