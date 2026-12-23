"""Frozen single-pass VOC joint inference for epoch21_best_joint.pth."""
import json
from pathlib import Path

import torch

from overall_rules import apply_selected


_RECIPE = json.loads((Path(__file__).parent / "output" / "selection.json").read_bytes())["selected"]


@torch.inference_mode()
def predict_optimized(model, images, geometry, cfg):
    """接收已加载的 FP32 评估模型、预处理图像批、对应几何信息和检查点配置。"""
    images = images.to(device=next(model.parameters()).device, dtype=torch.float32)
    with torch.autocast(images.device.type, enabled=False):
        outputs = model(images, geometry)
        raw = model.heads.predict(outputs, geometry, class_threshold=.5,
                                  score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
        items = []
        for i, (item, geo) in enumerate(zip(raw, geometry)):
            result = apply_selected(item, outputs["segmentation"][i], geo, _RECIPE)
            order = result["scores"].argsort(descending=True, stable=True)
            for key in ("boxes", "labels", "scores"):
                result[key] = result[key][order]
            items.append(result)
    return items
