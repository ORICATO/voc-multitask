import numpy as np
import torch
from candidates import CandidateImage
from voc_kd_inputs.overall_rules import _restored
from voc_kd_inputs.voc_heads import ImageGeometry


def setup():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def geo_from(row):
    return ImageGeometry.letterbox(tuple(int(n) for n in row["shape"]), (int(row["size"]),)*2)


def extract(outputs, i, geo):
    levels = CandidateImage(outputs["detection"], i, geo).levels
    box, label, score, level_id = [], [], [], []
    for level, pool in enumerate(levels):
        points, classes = torch.where(pool.scores > .01)
        values = pool.scores[points, classes]
        if len(values) > 2500:
            values, top = values.topk(2500)
            points, classes = points[top], classes[top]
        valid = pool.valid_boxes[points]
        box.append(pool.boxes[points[valid]])
        label.append(classes[valid] + 1)
        score.append(values[valid])
        level_id.append(torch.full_like(classes[valid], level))
    logits = outputs["segmentation"][i].float()
    return {
        "p": outputs["classification"][i].sigmoid().cpu().numpy(),
        "logits": logits.cpu().numpy(),
        "boxes": torch.cat(box).cpu().numpy(),
        "labels": torch.cat(label).cpu().numpy(),
        "scores": torch.cat(score).cpu().numpy(),
        "level": torch.cat(level_id).cpu().numpy(),
        "shape": np.array(geo.original_size), "size": geo.canvas_size[0],
        "mask": _restored(logits, geo).argmax(0).to(torch.uint8).cpu().numpy(),
    }
