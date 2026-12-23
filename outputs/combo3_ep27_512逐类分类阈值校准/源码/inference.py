"""Reproduce the selected configurations with a single backbone call per image."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from align_boxes import aligned, decode_variants
from branch_search import blend_detections
from cache_raw import extract, geo_from
from class_policy import routed_score
from evaluation import OUT
from fusion import decode, class_features, classify, original_joint_scores
from local_evidence import local_evidence
from logit_calibration import segment_logits
from quality import load_models
from spatial_evidence import cam_logits, change_logits, spatial_map
from small_recovery import build_pool, recover
from voc_kd_inputs.data import MEAN, STD
from voc_kd_inputs.overall_rules import apply_seg, prepare
from voc_kd_inputs.voc_heads import ImageGeometry


def preprocess(path, size):
    with Image.open(path) as raw:
        image=raw.convert("RGB")
    geo=ImageGeometry.letterbox((image.height,image.width),(size,size))
    h,w=geo.resized_size
    left,top=geo.pad_xy
    canvas=np.zeros((size,size,3),dtype=np.float32)
    canvas[top:top+h,left:left+w] = np.asarray(image.resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    return torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1).copy()),geo


def model_required(plans):
    return any(recipe["spec"][4] for plan in plans.values() if plan.get("detection")
               for recipe in plan["detection"]["recipes"])


def read_locked():
    return json.loads((OUT/"selected.json").read_text(encoding="utf-8"))["plans"]


@torch.inference_mode()
def extract_batch(model, samples):
    images, geometries = zip(*samples,strict=True)
    device = next(model.parameters()).device
    features = model.backbone(torch.stack(images).to(device))
    outputs = model.heads(features,geometries)
    class_maps = cam_logits(model.heads.classification, features[-1])
    raw = []
    for i,geo in enumerate(geometries):
        data = extract(outputs,i,geo)
        data["local"] = local_evidence(model.heads.classification,features[-1][i],geo)
        data["class_map"] = class_maps[i]
        raw.append(data)
    return raw


def detect_many(rows, plans, quality_models):
    catalog, active = [], {}
    for name,plan in plans.items():
        if not plan.get("detection"):
            continue
        spec = plan["detection"]
        for r in spec["recipes"]:
            if r not in catalog:
                catalog.append(r)
        active[name] = [catalog.index(spec["recipes"][i]) for i in spec["choice"]]
    decoded = decode_variants(rows, catalog, quality_models)
    results = {}
    for name,choices in active.items():
        box_scales = plans[name]["detection"]["scales"]
        results[name] = [aligned(blend_detections(detail, choices),row["shape"],box_scales)
                         for detail,row in zip(decoded,rows,strict=True)]
        if plans[name].get("recovery"):
            results[name] = [recover(det,build_pool(row),plans[name]["recovery"])
                             for det,row in zip(results[name],rows,strict=True)]
    return results


@torch.inference_mode()
def postprocess(rows, plans, models, device):
    detections = detect_many(rows, plans, models)
    results = {name:{"native":[],"joint":[]} for name in plans}
    for i,row in enumerate(rows):
        geo = geo_from(row)
        det = decode(row)
        info = class_features(row,det)
        native = {"mask":row["mask"],"class_present":row["p"]>=.5,
                  "class_probabilities":row["p"], **{k:det[k] for k in ("scores","labels","boxes")}}
        ctx = prepare({k:torch.as_tensor(v,device=device) for k,v in native.items()},
                      torch.as_tensor(row["logits"],device=device),geo)
        for name,plan in plans.items():
            if int(plan["size"]) != int(row["size"]):
                raise ValueError(f"{name} requires a different canvas size")
            if plan.get("classification"):
                rule = plan["classification"]
                confidence = routed_score(info,row["local"],rule)
                present = confidence>=np.asarray(rule["thresholds"])
            else:
                confidence = row["p"]
                present = classify(info,{})
            if plan.get("segmentation"):
                spec = plan["segmentation"]
                refined = segment_logits(ctx,spec)
                bias = torch.as_tensor(spec["bias"],device=device,dtype=refined.dtype)
                refined += bias[:,None,None]
                if plan.get("spatial"):
                    spatial = spatial_map(row["class_map"],geo)
                    refined = change_logits(refined,spatial,confidence,plan["classification"]["thresholds"],plan["spatial"])
                mask = refined.argmax(0).to(torch.uint8).cpu().numpy()
            else:
                mask = apply_seg(ctx,"image_and_box").cpu().numpy()
            if name in detections:
                boxes = detections[name][i]
            else:
                boxes = {"boxes":det["boxes"],"labels":det["labels"],"scores":original_joint_scores(row,det)}
            results[name]["native"].append(native)
            results[name]["joint"].append({"class_present":present, "class_probabilities":confidence, "mask":mask, **boxes})
    return results


@torch.inference_mode()
def predict_image(model, image_path, plan, models=None):
    """Public single-image entry. Load auxiliary scoring models once for repeated use."""
    data = extract_batch(model, [preprocess(Path(image_path), plan["size"])])
    configs = {"chosen":plan}
    if model_required(configs) and models is None:
        models = load_models()
    result = postprocess(data,configs,models or {},next(model.parameters()).device)["chosen"]
    return {key:items[0] for key,items in result.items()}
