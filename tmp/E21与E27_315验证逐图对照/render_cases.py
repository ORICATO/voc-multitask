"""Build a browseable image index and scientific comparison sheets."""
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"
CLASSES = ("飞机", "自行车", "鸟", "船", "瓶子", "公交车", "汽车", "猫", "椅子", "牛",
           "餐桌", "狗", "马", "摩托车", "人", "盆栽", "羊", "沙发", "火车", "电视")
VOC = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
       "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor")
CN = dict(zip(VOC, CLASSES, strict=True))
TASKS = {"all": "三任务均达标", "classification": "分类", "detection": "检测", "segmentation": "分割"}
NAMES = {"E27_only": "第27轮达标，E21未达标", "E21_only": "E21达标，第27轮未达标"}
FILES = {"E27_only": "第27轮达标_E21未达标", "E21_only": "E21达标_第27轮未达标"}


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def labels(items):
    return "、".join(CN.get(item, item) for item in items) or "无"


def describe(record):
    model_cls, model_det, model_seg = (record[k] for k in ("classification", "detection", "segmentation"))
    cls = "分类全对" if model_cls["pass"] else f"分类漏 {labels(model_cls['missed'])} / 多 {labels(model_cls['extra'])}"
    det = f"检测 TP {model_det['tp']} / FP {model_det['fp']} / FN {model_det['fn']}"
    seg = f"前景 mIoU {model_seg['foreground_iou']:.5f}" if model_seg["foreground_iou"] is not None else "前景 mIoU 缺失"
    return cls, det, seg


def palette():
    colors = np.zeros((256, 3), dtype=np.uint8)
    colors[1:21] = [
        (238, 87, 67), (43, 199, 144), (249, 156, 100), (95, 155, 247), (190, 97, 227),
        (230, 202, 48), (77, 201, 237), (135, 232, 118), (247, 129, 199), (176, 157, 231),
        (77, 233, 207), (226, 179, 100), (133, 195, 139), (131, 135, 249), (242, 122, 78),
        (94, 206, 132), (227, 119, 191), (109, 172, 235), (235, 219, 120), (164, 221, 100),
    ]
    return colors


def overlay(image, path, boxes, size, valid_pixels, gt=False):
    with Image.open(path) as source:
        mask = np.asarray(source)
    rgb = np.asarray(image).copy()
    touched = (mask > 0) & (mask < 21) & valid_pixels
    rgb[touched] = (rgb[touched] * .64 + palette()[mask[touched]] * .36).astype(np.uint8)
    result = ImageOps.contain(Image.fromarray(rgb), size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(result)
    sx, sy = result.width / image.width, result.height / image.height
    annotations = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        x1, y1 = int(x1 * sx), int(y1 * sy)
        x2, y2 = min(result.width - 1, int(x2 * sx)), min(result.height - 1, int(y2 * sy))
        color = "#95ebbc" if gt else "#86ddf7" if box["matched"] else "#fdab73"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        mark = CLASSES[box["class_id"] - 1]
        if not gt:
            mark += f" {box['confidence']:.2f}"
        annotations.append((x1, y1, mark, color))
    taken = []
    for x1, y1, mark, color in annotations:
        label_font = font(12, True)
        width = int(draw.textlength(mark, font=label_font)) + 7
        left = max(0, min(x1, result.width - width))
        for offset in (-17, 0, 17, -34, 34, 51):
            top = max(0, min(y1 + offset, result.height - 17))
            right, bottom = left + width, top + 16
            if any(left < b and right > a and top < d and bottom > c for a, c, b, d in taken):
                continue
            taken.append((left, top, right, bottom))
            draw.rectangle((left, top, right, bottom), fill="#101d2c")
            draw.text((left + 3, top), mark, font=label_font, fill=color)
            break
    return result


def fitted(draw, xy, text, f, width, color):
    if draw.textlength(text, font=f) > width:
        while text and draw.textlength(text + "…", font=f) > width:
            text = text[:-1]
        text += "…"
    draw.text(xy, text, font=f, fill=color)


def draw_sheet(root, direction, picks):
    width, header, row_h = 1090, 100, 328
    figure = Image.new("RGB", (width, header + row_h * len(picks) + 24), "#edf1f6")
    draw = ImageDraw.Draw(figure)
    draw.text((24, 15), NAMES[direction], font=font(31, True), fill="#1c2a42")
    draw.text((25, 62), "联合推理示例  ·  彩色区域为有效标注范围内的掩膜  ·  蓝框匹配，橙框误报，绿框为真值",
              font=font(17), fill="#394f69")
    for row, case in enumerate(picks):
        y = header + row * row_h
        draw.rounded_rectangle((18, y, width - 18, y + row_h - 10), radius=13, fill="white")
        changed = " / ".join(TASKS[t] for t in ("classification", "detection", "segmentation")
                             if case["joint"]["direction"][t] == direction)
        draw.text((33, y + 10), f"{case['image_id']}    变化项 {changed}", font=font(20, True), fill="#1f2c40")
        with Image.open(case["path"]) as source:
            raw = source.convert("RGB")
        mask_folder = root / "示例掩膜" / case["image_id"]
        with Image.open(mask_folder / "GT.png") as gt:
            valid_pixels = np.asarray(gt) != 255
        for col, model in enumerate(("GT", "E21", "E27")):
            x = 33 + col * 347
            name = {"GT": "真值", "E21": "E21 基线", "E27": "第 27 轮"}[model]
            draw.text((x, y + 46), name, font=font(17, True), fill="#293d56")
            detail = case["joint"].get(model)
            boxes = case["gt_boxes"] if model == "GT" else detail["detection"]["boxes"]
            tile = overlay(raw, mask_folder / f"{model}.png", boxes, (326, 190), valid_pixels, gt=model == "GT")
            draw.rectangle((x, y + 74, x + 325, y + 263), fill="#e1e8f0")
            figure.paste(tile, (x + (326 - tile.width)//2, y + 74 + (190 - tile.height)//2))
            if model == "GT":
                fitted(draw, (x, y + 270), f"标签 {labels(case['labels'])}", font(13),
                       322, "#2c4059")
                draw.text((x, y + 292), f"标注目标 {len(boxes)} 个", font=font(13), fill="#47617e")
            else:
                cls, det, seg = describe(detail)
                fitted(draw, (x, y + 268), cls, font(13), 322, "#2c4059")
                draw.text((x, y + 287), det, font=font(13), fill="#47617e")
                draw.text((x, y + 305), seg, font=font(13), fill="#47617e")
    figure.save(root / f"{FILES[direction]}_示例.png", optimize=True)


def write_index(root, records, summary):
    moved = [row for row in records if any(v in NAMES for mode in ("native", "joint")
                                           for v in row[mode]["direction"].values())]
    thumbs = root / "原图缩略图"
    thumbs.mkdir(exist_ok=True)
    for row in moved:
        with Image.open(row["path"]) as raw:
            thumb = ImageOps.contain(raw.convert("RGB"), (205, 132), Image.Resampling.LANCZOS)
            thumb.save(thumbs / f"{row['image_id']}.jpg", quality=86)

    def card(row, mode):
        image_id = html.escape(row["image_id"])
        ref = f"原图缩略图/{image_id}.jpg"
        names = [html.escape(" · ".join(describe(row[mode][name]))) for name in ("E21", "E27")]
        return (
            f'<article><a href="{ref}"><img src="{ref}" loading="lazy" alt="{image_id}"></a>'
            f'<strong>{image_id}</strong><p><b>E21</b> {names[0]}</p><p><b>第27轮</b> {names[1]}</p></article>'
        )

    blocks = []
    for mode in ("joint", "native"):
        blocks.append(f'<h2>{"联合" if mode == "joint" else "原生"}推理</h2>')
        for task, title in TASKS.items():
            halves = []
            for direction, title_dir in NAMES.items():
                selected = [row for row in moved if row[mode]["direction"][task] == direction]
                halves.append(f'<h3>{title_dir} · {len(selected)} 张</h3><div class="grid">' +
                              "".join(card(row, mode) for row in selected) + "</div>")
            attr = " open" if mode == "joint" and task == "all" else ""
            totals = summary["counts"][mode][task]
            a, b = totals.get("E27_only", 0), totals.get("E21_only", 0)
            blocks.append(f'<details{attr}><summary>{title}（第27轮单独达标 {a} / E21 单独达标 {b}）</summary>' +
                          "".join(halves) + "</details>")
    css = """body{font-family:Microsoft YaHei,Arial,sans-serif;background:#f1f5f9;color:#203149;margin:0}
    main{max-width:1180px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 15px}
    p{line-height:1.55}a{color:#145d90}details{background:#fff;margin:12px 0;padding:13px;border:1px solid #dce5ef;border-radius:8px}
    summary{font-weight:bold;cursor:pointer}h3{font-size:16px;margin:16px 0 8px}
    .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:10px}
    article{border:1px solid #e1e7ef;border-radius:6px;padding:8px;overflow-wrap:anywhere}
    img{width:100%;height:130px;object-fit:contain;background:#e8eef5;display:block;margin:0 0 5px}
    article p{margin:5px 0;font-size:12px}"""
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>E21 与第 27 轮逐图对照</title>
    <style>{css}</style></head><body><main>
    <h1>315 张验证集逐图对照</h1>
    <p>E21 原始基线和 combo3 第 27 轮权重使用同一批图及相同推理设置。</p>
    <p>分类要求全部有效标签正确。检测在置信度至少 0.50 时要求同类 IoU≥0.50 一对一匹配全部真值框，且误报为零。
    分割按忽略标签 255 后的逐图前景 mIoU≥0.50 作为浏览参考。三任务均达标需要同时满足三项。</p>
    <p><a href="315张逐图指标与判定.csv">315 张完整明细</a> ·
    <a href="第27轮达标_E21未达标.csv">第 27 轮单独达标清单</a> ·
    <a href="E21达标_第27轮未达标.csv">E21 单独达标清单</a></p>
    {"".join(blocks)}</main></body></html>"""
    (root / "逐图查看.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    records = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    lookup = {row["image_id"]: row for row in records}
    for direction, ids in summary["examples_joint"].items():
        if ids:
            draw_sheet(root, direction, [lookup[i] for i in ids])
    write_index(root, records, summary)
    print("Both paired direction sheets and the full local image index generated.")
