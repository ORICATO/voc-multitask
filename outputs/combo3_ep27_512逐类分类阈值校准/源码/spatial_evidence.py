import numpy as np
import torch
import torch.nn.functional as F


def cam_logits(head, features):
    return head.classifier(features.permute(0,2,3,1).float()).permute(0,3,1,2).contiguous()


def spatial_map(cam, geo):
    left, top = geo.pad_xy
    h,w = geo.resized_size
    resized = F.interpolate(cam[None], size=geo.canvas_size, mode="bilinear", align_corners=False)
    restored = F.interpolate(resized[:,:,top:top+h,left:left+w],size=geo.original_size,
                            mode="bilinear",align_corners=False)[0]
    return (restored/20.).tanh()


def change_logits(scores, spatial, confidence, thresholds, spec):
    weight, presence, bg = spec
    out = scores.clone()
    if weight:
        out[1:] += weight * spatial
    if presence:
        margin = torch.as_tensor(np.asarray(confidence)-np.asarray(thresholds),device=out.device,dtype=out.dtype)
        out[1:] += presence*(margin/.20).tanh()[:,None,None]
    out[0] += bg
    return out
