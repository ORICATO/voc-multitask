"""Single-forward VOC rules. Each task reads the unmodified heads of one model."""
from functools import cached_property

import torch
import torch.nn.functional as F


PLANT = 15
ALL = {
    "cls": ("identity", "det080", "det065", "det050", "box_and_mask", "det_or_large_mask"),
    "det": ("identity", "image_prior", "box_mask", "image_and_box_mask"),
    "seg": ("identity", "bg_bias_minus035", "bg_bias_plus035", "image_prior075",
            "image_prior150", "image_and_box"),
}
BG_BIAS = {"bg_bias_minus035": -0.35, "bg_bias_plus035": 0.35}


def _restored(logits, geo):
    """Same bilinear canvas, crop, mirror and original-size steps as SegmentationHead."""
    canvas = F.interpolate(logits[None].float(), size=geo.canvas_size,
                           mode="bilinear", align_corners=False)
    left, top = geo.pad_xy
    h, w = geo.resized_size
    crop = canvas[:, :, top:top+h, left:left+w]
    if geo.flipped:
        crop = crop.flip(-1)
    return F.interpolate(crop, size=geo.original_size, mode="bilinear", align_corners=False)[0]


class _Context:
    def __init__(self, item, seg_sample, geo):
        self.p = item["class_probabilities"].float()
        self.boxes = item["boxes"]
        self.labels = item["labels"].long()         # class IDs 1..20
        self.scores = item["scores"].float()
        self.mask = item["mask"]                    # native original-image mask, background ID 0
        self.seg_sample = seg_sample
        self.geo = geo

    def per_class_max(self, scores):
        values = self.p.new_zeros(20)
        return values.scatter_reduce_(0, self.labels - 1, scores, reduce="amax", include_self=True)

    @cached_property
    def det_max(self):
        return self.per_class_max(self.scores)

    @cached_property
    def mask_share(self):
        freq = torch.bincount(self.mask.reshape(-1).long(), minlength=21)
        return freq[1:].float() / self.mask.numel()

    @cached_property
    def support(self):
        """Fraction of 7×7 box-interior samples labelled as the box's own class."""
        h, w = self.mask.shape
        xy0, xy1 = self.boxes.float().split(2, dim=1)
        t = (torch.arange(7, device=self.mask.device) + 0.5) / 7
        grid = xy0[:, :, None] + (xy1 - xy0)[:, :, None] * t
        xs = grid[:, 0].floor().long().clamp(0, w-1)
        ys = grid[:, 1].floor().long().clamp(0, h-1)
        return (self.mask[ys[:, :, None], xs[:, None, :]] == self.labels[:, None, None]).float().mean((1, 2))

    @cached_property
    def restored(self):
        return _restored(self.seg_sample, self.geo)

    @cached_property
    def image_penalty(self):
        # A confident classification OR detection protects the corresponding segment.
        reliability = torch.maximum(self.p, self.det_max)
        penalty = (1 - reliability).square()
        # The edited image classifier has a strongly shifted plant bias. Do not
        # suppress its mask on the strength of the classification output.
        penalty[PLANT] = 0.
        return penalty

    @cached_property
    def box_boost(self):
        """At each pixel use the highest covering box score of its class above .5."""
        import math
        h, w = self.mask.shape
        canvas = self.seg_sample.new_zeros((21, h, w), dtype=torch.float32)
        keep = self.scores >= .5
        packed = torch.cat((self.boxes[keep], self.labels[keep,None], self.scores[keep,None]), 1)
        for x0,y0,x1,y1,label,score in packed.tolist():
            # Include pixel centers in the original continuous xyxy rectangle.
            a, b = max(0, math.ceil(x0-.5)), max(0, math.ceil(y0-.5))
            c, d = min(w, math.ceil(x1-.5)), min(h, math.ceil(y1-.5))
            if a<c and b<d:
                region = canvas[int(label), b:d, a:c]
                region.clamp_min_(score)
        return canvas


def prepare(item, seg_sample, geo):
    """Prepare a single image. Expensive spatial features are computed on demand."""
    return _Context(item, seg_sample, geo)


def apply_cls(ctx, name):
    present = ctx.p >= .5
    if name == "identity":
        pass
    elif name in ("det080", "det065", "det050"):
        threshold = {"det080":.80, "det065":.65, "det050":.50}[name]
        present |= ctx.det_max >= threshold
    elif name == "box_and_mask":
        supported = ctx.per_class_max(ctx.scores * (ctx.support >= .10))
        present |= (ctx.det_max >= .75) | (supported >= .40)
    elif name == "det_or_large_mask":
        present |= (ctx.det_max >= .65) | (ctx.mask_share >= .01)
    else:
        raise ValueError(f"Unknown classification rule {name}")
    # Always retain the incumbent's exact decision for this class, including ties.
    present[PLANT] = (ctx.p[PLANT] >= .5) | (ctx.det_max[PLANT] >= .5)
    return present


def apply_det(ctx, name):
    if name == "identity":
        return ctx.scores
    if name not in ALL["det"]:
        raise ValueError(f"Unknown detection rule {name}")
    score = ctx.scores
    if name in ("image_prior","image_and_box_mask"):
        reliability = torch.where(ctx.labels == PLANT+1, 1., ctx.p[ctx.labels-1])
        score = score * (.65 + .35 * reliability)
    if name in ("box_mask","image_and_box_mask"):
        # Preserve thin objects: sampling support saturates at a quarter of the box area.
        reliability = (4 * ctx.support).clamp(max=1).sqrt()
        score = score * (.65 + .35 * reliability)
    return score


def apply_seg(ctx, name):
    if name == "identity":
        return ctx.mask
    if name in BG_BIAS:
        # A constant addition to the pre-resize logit is algebraically the same
        # change as adding it to the final Conv2d background-channel bias.
        logits = ctx.seg_sample.float().clone()
        logits[0] += BG_BIAS[name]
        return _restored(logits, ctx.geo).argmax(0).to(torch.uint8)
    if name not in ("image_prior075","image_prior150","image_and_box"):
        raise ValueError(f"Unknown segmentation rule {name}")
    strength = 1.5 if name=="image_prior150" else .75
    scores = ctx.restored.clone()
    scores[1:] -= strength * ctx.image_penalty[:,None,None]
    if name == "image_and_box":
        scores += .8 * ctx.box_boost
    return scores.argmax(0).to(torch.uint8)


@torch.inference_mode()
def apply_selected(item, seg_sample, geo, selected):
    """Apply three signed-off rules to native heads.predict output for one image.

    Return raw classification probabilities alongside the final binary decisions.
    Detection scores always stay aligned with the native boxes and labels.
    """
    ctx = prepare(item, seg_sample, geo)
    return {**item, "class_present": apply_cls(ctx, selected["cls"]),
            "scores": apply_det(ctx, selected["det"]), "mask": apply_seg(ctx, selected["seg"])}
