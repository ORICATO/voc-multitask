import numpy as np
from components import component_info, integrate
from det_screen import apply_detection


def render_detections(det, image, recipe):
    voted = apply_detection(det, recipe)
    if not any(recipe["component"][:3]):
        return voted
    cinfo = component_info(image["mask"],voted,image["p"])
    return integrate(voted,cinfo,recipe["component"])


def blend_detections(options, selected):
    # Apply one rule per predicted category, then restore the common image budget.
    by_label=np.asarray(selected,dtype=int)
    categories, boxes, scores=[],[],[]
    for j in np.unique(by_label):
        det=options[int(j)]
        keep=by_label[det["labels"]-1] == j
        categories.append(det["labels"][keep])
        boxes.append(det["boxes"][keep])
        scores.append(det["scores"][keep])
    total=np.concatenate(scores)
    top=np.argsort(-total,kind="stable")[:100]
    return {"labels":np.concatenate(categories)[top],"boxes":np.concatenate(boxes)[top],"scores":total[top]}
