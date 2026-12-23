"""用原模型分类头和 FCOS 后处理结果判定图中是否有盆栽。

原模型进入 eval 模式后，可在 torch.inference_mode() 中调用：

    outputs = model(images, geometry)
    items = model.heads.predict(outputs, geometry, class_threshold=0.5,
                               score_threshold=cfg["score_threshold"], nms_iou=cfg["nms_iou"])
    present = plant_presence(outputs["classification"], items)

present 的形状为 [批量大小, 20]。present[:, 15] 是最终的盆栽布尔判定。
"""

import torch


@torch.no_grad()
def plant_presence(logits, detections):
    """输入 [B, 20] 分类 logits 和按相同图片顺序排列的 FCOS 后处理字典。"""
    if logits.ndim != 2 or logits.shape[1] != 20 or len(detections) != logits.shape[0]:
        raise ValueError("Expected logits of shape [B, 20] and one detection dictionary per image")
    present = logits.float().sigmoid() >= 0.5
    hits = []
    for item in detections:
        labels, scores = item["labels"], item["scores"]
        if labels.ndim != 1 or scores.shape != labels.shape:
            raise ValueError("Expected aligned one-dimensional FCOS labels and scores")
        # VOC 分类从 0 编号，FCOS 前景标签从 1 编号。框已通过几何筛选和 NMS。
        hits.append(((labels == 16) & (scores.float() >= 0.5)).any())
    if hits:
        present[:, 15] |= torch.stack(hits).to(device=logits.device)
    return present
