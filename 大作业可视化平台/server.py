# -*- coding: utf-8 -*-
"""可视化平台后端（VOC 三任务模型）。

上传一张图片，一次前向完成三个推理任务：整图分类、目标检测、语义分割。
Web 部分只用 Python 标准库，不需要额外安装 Flask / Gradio。
"""
from __future__ import annotations

import base64
import colorsys
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VOC_DIR = ROOT / "VOC_model"
sys.path.insert(0, str(VOC_DIR / "src"))

import numpy as np
from PIL import Image, ImageDraw
from protocol import NAMES

# 中文类别名（与原项目 settings.py 一致）
ZH = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()

# 20 个类别的调色板：按黄金比例分布色相，保证相邻类别颜色差异明显
COLORS = []
for _i in range(20):
    _r, _g, _b = colorsys.hsv_to_rgb((_i * 0.61803398875) % 1.0, 0.75, 1.0)
    COLORS.append((int(_r * 255), int(_g * 255), int(_b * 255)))


def hex_color(index):
    """index 为 1~20 的类别编号。"""
    r, g, b = COLORS[index - 1]
    return "#%02x%02x%02x" % (r, g, b)


_model = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_model():
    """模型只在第一次请求时加载，全程复用一次。"""
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                print("[平台] 正在加载 VOC 三任务模型 ...", flush=True)
                from predict import Predictor
                weights = VOC_DIR / "model" / "VOC_ConvNeXtV2_Base.pth"
                _model = Predictor(weights, device="cpu")
                print("[平台] 模型加载完成", flush=True)
    return _model


def png_b64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def run_infer(data_url, recipe):
    """接收前端 base64 图片，返回三个任务的推理结果和可视化 PNG。"""
    if "," not in data_url:
        raise ValueError("图片数据格式不正确")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    image = Image.open(io.BytesIO(raw)).convert("RGB")

    # VOC 模型直接接受 RGB uint8 数组（H, W, 3）
    array = np.asarray(image)
    started = time.time()
    with _infer_lock:
        out = get_model().predict(array)
    elapsed = time.time() - started

    # VOC 输出：prob / present / float_det[N,6: x1,y1,x2,y2,类号0-19,分数] / mask
    probs = np.asarray(out["prob"], dtype=float).ravel()
    present = np.asarray(out["present"]).ravel().astype(bool)
    det = np.asarray(out["float_det"], dtype=float).reshape(-1, 6)
    labels = det[:, 4].astype(int) + 1          # 0-19 -> 1-20
    scores = det[:, 5]
    boxes = det[:, :4]                          # 原图连续坐标 XYXY
    mask = np.asarray(out["mask"], dtype=np.uint8)

    # ---- 推理一：整图分类 ----
    classes = [
        {"name": NAMES[i], "zh": ZH[i], "prob": round(float(probs[i]), 4),
         "present": bool(present[i])}
        for i in range(20)
    ]
    top_order = np.argsort(-probs)[:8]
    top = [classes[int(i)] for i in top_order]

    # ---- 推理二：目标检测 ----
    # 模型会保留低分候选供界面过滤；这里只展示分数 >= 0.05 的框
    keep = np.where(scores >= 0.05)[0]
    keep = keep[np.argsort(-scores[keep])][:120]
    detections = []
    for i in keep:
        label = int(labels[i])
        if not 1 <= label <= 20:
            continue
        detections.append({
            "label": NAMES[label - 1],
            "zh": ZH[label - 1],
            "color": hex_color(label),
            "score": round(float(scores[i]), 4),
            "box": [round(float(v), 1) for v in boxes[i]],
        })

    # 在原图上画检测框（英文标签避免字体缺字）
    drawn = image.copy()
    draw = ImageDraw.Draw(drawn)
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = tuple(int(det["color"][k:k + 2], 16) for k in (1, 3, 5))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = "%s %.2f" % (det["label"], det["score"])
        left, top_px, right, bottom = draw.textbbox((x1, y1), text)
        draw.rectangle([left, top_px, right, bottom], fill=color)
        draw.text((x1, y1), text, fill=(255, 255, 255))

    # ---- 推理三：语义分割 ----
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    seen = set()
    for cls in range(1, 21):
        area = mask == cls
        if not area.any():
            continue
        seen.add(cls)
        rgba[area, :3] = COLORS[cls - 1]
        rgba[area, 3] = 175
    seg_only = Image.fromarray(rgba, "RGBA")
    seg_overlay = Image.alpha_composite(image.convert("RGBA"), seg_only)

    return {
        "recipe": recipe,
        "elapsed": round(elapsed, 3),
        "size": [image.width, image.height],
        "classes": classes,
        "top": top,
        "detections": detections,
        "seg_classes": [
            {"name": NAMES[c - 1], "zh": ZH[c - 1], "color": hex_color(c)}
            for c in sorted(seen)
        ],
        "detection_png": png_b64(drawn),
        "segmentation_png": png_b64(seg_overlay),
        "mask_png": png_b64(seg_only),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("[HTTP] " + fmt % args, flush=True)

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            page = Path(__file__).with_name("index.html")
            self._send(200, page.read_bytes(), "text/html; charset=utf-8")
        elif path == "/health":
            self._send(200, {"model_loaded": _model is not None})
        else:
            self._send(404, {"error": "页面不存在"})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/infer":
            self._send(404, {"error": "接口不存在"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length) or b"{}")
            data_url = request.get("image", "")
            recipe = request.get("recipe", "R")
            if not isinstance(data_url, str) or not data_url:
                raise ValueError("请先上传图片")
            self._send(200, run_infer(data_url, recipe))
        except Exception as exc:
            traceback.print_exc()
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    print("[平台] 已启动：http://%s:%d" % (host, port), flush=True)
    print("[平台] 按 Ctrl+C 停止", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
