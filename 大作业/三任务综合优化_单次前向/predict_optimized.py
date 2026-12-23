"""课程三任务模型的单次前向推理入口。

检查点为 ../小盆栽误报约束_特征诊断与权重编辑/补充实验/output/extra_edited.pt，
SHA-256 为 ba461140d3f69a518f40ef41a4b1f804b9463a33890a3477e886adf676906d97。
在同一模型上加载 saved["model"]，调用 model.float().eval() 后使用：

    items = predict_optimized(model, images, geometry, saved["args"])
    present = items[0]["class_present"]  # 长度 20 的 bool 张量
    labels = present.long() * 2 - 1      # 转为提交使用的 +1/-1

class_probabilities 保留分类头的原始概率。boxes、labels、scores 按校准后
的分数降序对齐，mask 是原图尺寸的 uint8 掩膜。函数返回内存中的预测，
本轮逐图对照文件位于本目录的 output/hold.jsonl。
"""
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
