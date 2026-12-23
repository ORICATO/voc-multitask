import numpy as np


def combine(det, spec):
    a, support_scale, image, density, quality, fitted, inside = spec
    ratio = det["support"] if not inside else det["inner"]
    score = det["scores"] * ((1-a)+a*np.sqrt(np.minimum(1,ratio/support_scale)))
    if image:
        score = score * ((1-image) + image*np.sqrt(det["prob"]))
    if density:
        score = score * ((1-density) + density*np.minimum(1, np.sqrt(det["mass"]/3)))
    if quality:
        q = np.clip(det["iou"] if fitted == "iou" else det["hit"],1.e-6,1.)
        score = score * ((1-quality) + quality*q)
    return score


def box_options(det):
    return np.concatenate([det["boxes"][None], det["votes"], (det["votes"]+det["boxes"][None])*.5],axis=0)


def apply_detection(det, bundle):
    return {"boxes":box_options(det)[bundle["vote"]], "labels":det["labels"],
            "scores":combine(det,bundle["spec"])}
