"""Export presentation-ready scientific comparisons of six chosen validation images."""
import html
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[2]
TEMP = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs" / "E21与E27_315验证逐图对照"
OUTPUT = SOURCE / "精选同图对照"
TRUTH = Path(r"大作业\VOCdataset\trainval\trainval_segmentations")
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
ZH = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()
CN = dict(zip(VOC, ZH, strict=True))
PALETTES = {"ink": "#142b42", "muted": "#49617a", "fade": "#e9eff4", "green": "#177a71",
            "outline": "#cfdce8", "orange": "#9e4325", "focus": "#efb531", "picture": "#e7edf3"}
CHOICES = (
    {"direction": "优势", "task": "分类", "id": "2008_003691", "name": "补回被遮挡的汽车标签", "class": "car",
     "file": "优势_分类_2008_003691.png",
     "evidence": "两侧汽车都在课程标注中。E21 只输出公交车，第 27 轮补回汽车标签，两类均与真值一致。"},
    {"direction": "优势", "task": "检测", "id": "2010_001131", "name": "补回餐桌，瓶子的框更贴合", "target": 0,
     "file": "优势_检测_2010_001131.png",
     "evidence": "餐桌候选的置信度从 0.467 升到 0.548，达到输出阈值。瓶子框与真框的 IoU 从 0.815 升到 0.949。"},
    {"direction": "优势", "task": "分割", "id": "2010_002032", "name": "餐桌前沿和桌腿分得更完整", "class": "diningtable",
     "file": "优势_分割_2010_002032.png",
     "evidence": "比较同一餐桌类别。IoU 从 0.486 升到 0.671，漏分像素从 4,746 降到 2,727。"},
    {"direction": "不足", "task": "分类", "id": "2008_005747", "name": "汽车特写新增摩托车误报", "class": "motorbike",
     "file": "不足_分类_2008_005747.png",
     "evidence": "课程标注只有汽车。E21 输出汽车，第 27 轮同时输出汽车和摩托车，多报了一个类别。"},
    {"direction": "不足", "task": "检测", "id": "2009_003063", "name": "右侧小狗因候选分数过低而漏检", "target": 1,
     "file": "不足_检测_2009_003063.png",
     "evidence": "第 27 轮的右犬候选框与真框 IoU 仍有 0.828，置信度从 E21 的 0.844 降到 0.272，未达到 0.50 输出阈值。"},
    {"direction": "不足", "task": "分割", "id": "2010_000639", "name": "左侧椅子的侧面大面积漏分", "class": "chair",
     "file": "不足_分割_2010_000639.png",
     "evidence": "比较同一椅子类别。IoU 从 0.762 降到 0.391，漏分像素从 6,945 增到 17,733。"},
)


def font(size, bold=False):
    p = "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"
    return ImageFont.truetype(p, size)


def labels(items):
    return "、".join(CN[item] for item in items) or "无"


def wrapped(pen, xy, text, size, maximum, fill="#233d55", spacing=7):
    f = font(size)
    lines, line = [], ""
    for symbol in text:
        if line and pen.textlength(line + symbol, font=f) > maximum:
            lines.append(line)
            line = ""
        line += symbol
    lines.append(line)
    for i, sentence in enumerate(lines):
        pen.text((xy[0], xy[1] + i * (size + spacing)), sentence, font=f, fill=fill)


def overlap(a, b):
    inner = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    x = (a[2]-a[0])*(a[3]-a[1])
    y = (b[2]-b[0])*(b[3]-b[1])
    return inner / max(x+y-inner, 1.e-9)


def boxed(raw, boxes):
    photo = ImageOps.contain(raw, (450, 337), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(photo)
    sx, sy = photo.width/raw.width, photo.height/raw.height
    tags = []
    for box, color, label, focus, dashed in boxes:
        x1, y1, x2, y2 = box
        x1, y1 = round(x1*sx), round(y1*sy)
        x2, y2 = min(photo.width-1, round(x2*sx)), min(photo.height-1, round(y2*sy))
        if dashed:
            for x in range(x1, x2, 14):
                for y in (y1, y2):
                    pen.line(((x,y),(min(x+8,x2),y)), fill=color, width=3)
            for y in range(y1, y2, 14):
                for x in (x1, x2):
                    pen.line(((x,y),(x,min(y+8,y2))), fill=color, width=3)
        else:
            pen.rectangle((x1, y1, x2, y2), outline=color, width=4 if focus else 2)
        tags.append((int(focus), x1, y1, label, color))
    taken = []
    label_font = font(17, True)
    for _, x, y, label, color in sorted(tags, reverse=True):
        box_width = int(pen.textlength(label, font=label_font)) + 12
        left = max(0, min(x, photo.width-box_width))
        for offset in (-27, 0, 27, -54, 54):
            top = max(0, min(y+offset, photo.height-26))
            right, bottom = left+box_width, top+25
            if any(left < r and right > l and top < b and bottom > t for l,t,r,b in taken):
                continue
            taken.append((left,top,right,bottom))
            pen.rounded_rectangle((left,top,right,bottom), radius=3, fill="#0d1c28")
            pen.text((left+6,top+1), label, font=label_font, fill=color)
            break
    return photo


def masked(raw, truth, prediction, cls_id):
    photo = np.array(raw).copy()
    valid = truth != 255
    true = truth == cls_id
    if prediction is None:
        selections = [(true, (25, 211, 171))]
    else:
        predicted = prediction == cls_id
        selections = [(predicted & true & valid, (25,211,171)),
                      (~predicted & true & valid, (255,209,62)),
                      (predicted & ~true & valid, (255,101,57))]
    for select,color in selections:
        photo[select] = .42 * photo[select] + .58 * np.array(color)
    return ImageOps.contain(Image.fromarray(photo), (450,337), Image.Resampling.LANCZOS)


def classification_panels(raw, choice, record):
    ordinary = ImageOps.contain(raw, (450,337), Image.Resampling.LANCZOS)
    panels = []
    for name in ("GT","E21","E27"):
        if name == "GT":
            reference = []
            if choice["direction"] == "优势":
                reference = [(b["xyxy"], "#ffd36a", "汽车标注", True, False)
                             for b in record["gt_boxes"] if ZH[b["class_id"]-1] == "汽车"]
            tile = boxed(raw, reference) if reference else ordinary
            panels.append((tile, f"标注 {labels(record['labels'])}", "", PALETTES["ink"]))
            continue
        item = record["joint"][name]["classification"]
        note = "有效标签全对"
        if item["missed"]:
            note = f"漏判 {labels(item['missed'])}"
        if item["extra"]:
            note = f"多报 {labels(item['extra'])}"
        panels.append((ordinary, f"输出 {labels(item['accepted'])}", note,
                       PALETTES["green"] if item["pass"] else PALETTES["orange"]))
    note = "金框用于指出标注中的两辆汽车" if choice["direction"] == "优势" else "分类对比显示图像级标签"
    return panels, note


def detection_panels(raw, choice, record, diagnostic):
    i = choice["target"]
    target = record["gt_boxes"][i]
    target_label = ZH[target["class_id"]-1]
    ground = [(b["xyxy"], "#ffd36a" if j==i else "#9be9c1", ZH[b["class_id"]-1],
               j==i, False) for j,b in enumerate(record["gt_boxes"])]
    panes = [(boxed(raw,ground), f"标注 {len(ground)} 个目标", f"金框标出本图对比的{target_label}", PALETTES["ink"])]
    for name in ("E21","E27"):
        det = record["joint"][name]["detection"]
        focus_pass = bool(det["matched_targets"][i])
        options = [j for j,b in enumerate(det["boxes"])
                   if b["class_id"]==target["class_id"] and b["matched"] and overlap(b["xyxy"],target["xyxy"])>=.5]
        focus_idx = max(options,key=lambda j:overlap(det["boxes"][j]["xyxy"],target["xyxy"])) if focus_pass and options else -1
        boxes = []
        for j,b in enumerate(det["boxes"]):
            color = "#ffd36a" if j==focus_idx else "#86ddf7" if b["matched"] else "#fdab73"
            boxes.append((b["xyxy"],color,f"{ZH[b['class_id']-1]} {b['confidence']:.2f}",j==focus_idx,False))
        if not focus_pass:
            boxes.append((target["xyxy"],"#ffd36a",f"漏检 {target_label}",True,True))
        proposal = diagnostic[name]["best_box_by_target"][i]
        extra = f"{target_label}候选 {proposal['score']:.3f}" if proposal else f"{target_label}无达标候选"
        extra += "  ·  达到阈值" if focus_pass else "  ·  未进入输出"
        panes.append((boxed(raw,boxes),
                      f"匹配 {det['tp']}/{len(ground)}   漏检 {det['fn']}   误报 {det['fp']}",extra,
                      PALETTES["green"] if focus_pass else PALETTES["orange"]))
    return panes, "仅展示置信度 ≥ 0.50 的输出框。金色虚线标出漏检的真值位置。"


def segmentation_panels(raw, choice, diagnostic):
    image_id = choice["id"]
    category = choice["class"]
    cls_id = VOC.index(category)+1
    target_name = CN[category]
    with Image.open(TRUTH / f"{image_id}.png") as file:
        truth = np.asarray(file).copy()
    true_pixels = diagnostic["E21"]["class_masks"][category]["true_pixels"]
    panes = [(masked(raw,truth,None,cls_id),f"{target_name}真值区域",f"标注 {true_pixels:,} 像素",PALETTES["ink"])]
    for model in ("E21","E27"):
        with Image.open(TEMP/"masks"/model/f"{image_id}.png") as file:
            predicted = np.asarray(file).copy()
        info = diagnostic[model]["class_masks"][category]
        pane = masked(raw,truth,predicted,cls_id)
        better = (model=="E27") == (choice["direction"]=="优势")
        panes.append((pane,f"{target_name}类 IoU  {info['iou']:.4f}",
                      f"漏分 {info['fn']:,} 像素  ·  多分 {info['fp']:,} 像素",
                      PALETTES["green"] if better else PALETTES["orange"]))
    return panes,"青绿为目标类匹配区域，黄色为漏分，橙色为多分。"


def validate_case(choice, row, metrics):
    assert row["image_id"] == choice["id"]
    improve = choice["direction"] == "优势"
    task = choice["task"]
    current = row["joint"]
    if task == "分类":
        losing = current["E21" if improve else "E27"]["classification"]
        assert choice["class"] in losing["missed" if improve else "extra"]
        assert current["E27" if improve else "E21"]["classification"]["pass"]
    elif task == "检测":
        i = choice["target"]
        assert bool(current["E27"]["detection"]["matched_targets"][i]) == improve
        assert bool(current["E21"]["detection"]["matched_targets"][i]) != improve
        assert (metrics["E27"]["best_box_by_target"][i]["score"] >= .50) == improve
    else:
        c = choice["class"]
        assert (metrics["E27"]["class_masks"][c]["iou"] > metrics["E21"]["class_masks"][c]["iou"]) == improve
        assert metrics["E21"]["class_masks"][c]["true_pixels"] == metrics["E27"]["class_masks"][c]["true_pixels"]


def render(choice, record, diagnostic):
    validate_case(choice, record, diagnostic)
    with Image.open(record["path"]) as item:
        raw = item.convert("RGB")
    task = choice["task"]
    if task == "分类":
        panels, note = classification_panels(raw,choice,record)
    elif task == "检测":
        panels, note = detection_panels(raw,choice,record,diagnostic)
    else:
        panels, note = segmentation_panels(raw,choice,diagnostic)
    board = Image.new("RGB",(1600,900),"#f3f6fa")
    pen = ImageDraw.Draw(board)
    accent = PALETTES["green"] if choice["direction"]=="优势" else PALETTES["orange"]
    pen.text((59,26),f"{task}  /  第27轮{choice['direction']}",font=font(25,True),fill=accent)
    pen.text((57,68),choice["name"],font=font(47,True),fill=PALETTES["ink"])
    pen.text((59,130),f"图像 {choice['id']}  ·  315 张验证集  ·  同一原图、联合推理",
             font=font(22),fill=PALETTES["muted"])
    for i,((image,head,detail,color),title) in enumerate(zip(panels,("标注真值","E21 基线","第 27 轮"),strict=True)):
        x = 55+i*505
        pen.rounded_rectangle((x,178,x+480,714),radius=15,fill="white",outline=PALETTES["outline"],width=1)
        pen.text((x+15,192),title,font=font(25,True),fill=PALETTES["ink"])
        pen.rounded_rectangle((x+15,231,x+464,567),radius=5,fill=PALETTES["picture"])
        board.paste(image,(x+15+(450-image.width)//2,231+(337-image.height)//2))
        wrapped(pen,(x+15,585),head,25,446,fill=PALETTES["ink"])
        if detail:
            wrapped(pen,(x+15,635),detail,21,446,fill=color)
    pen.rounded_rectangle((55,739,1545,868),radius=13,fill="#eaf0f6")
    wrapped(pen,(76,752),choice["evidence"],25,1440,fill=PALETTES["ink"])
    wrapped(pen,(76,826),note,18,1440,fill=PALETTES["muted"])
    board.save(OUTPUT/choice["file"],optimize=True)


def gallery():
    cards = {}
    for direction in ("优势","不足"):
        rows = [choice for choice in CHOICES if choice["direction"]==direction]
        cards[direction] = "".join(
            '<article><a href="'+quote(c["file"])+'"><img src="'+quote(c["file"])+'" alt="'+html.escape(c["name"])+'"></a>'+
            f'<h3>{c["task"]} · {c["id"]}</h3><p>{html.escape(c["evidence"])}</p></article>' for c in rows
        )
    style = """*{box-sizing:border-box}body{margin:0;background:#f1f5f9;color:#142b42;font-family:Microsoft YaHei,Arial,sans-serif}
    main{max-width:1180px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 12px}p{line-height:1.55}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}
    article{background:white;border:1px solid #d5e0eb;border-radius:10px;overflow:hidden}
    article img{display:block;width:100%;height:auto}article h3,article p{margin:12px 15px}
    article h3{font-size:17px}article p{font-size:14px;color:#405c75}a{color:#145d90}
    h2{margin:26px 0 10px}"""
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>E21 与第 27 轮精选同图对照</title>
    <style>{style}</style></head><body><main>
    <h1>E21 与第 27 轮精选同图对照</h1>
    <p>从完整 315 张验证集的双向结果中筛选。每张图并列展示标注真值、E21 和第 27 轮，使用同一份原图与联合推理规则。点击图像可看大图。</p>
    <p><a href="六图总览.png">查看优势与不足总览</a></p>
    <h2>第 27 轮的优势</h2><section class="cards">{cards["优势"]}</section>
    <h2>第 27 轮的不足</h2><section class="cards">{cards["不足"]}</section>
    <p><a href="../逐图查看.html">查看 315 张逐图名单</a> · <a href="../315张逐图指标与判定.csv">下载完整数据</a></p>
    </main></body></html>"""
    (OUTPUT/"同图对照图集.html").write_text(page,encoding="utf-8")


def overview():
    board = Image.new("RGB",(1800,1518),"#f3f6fa")
    for i, choice in enumerate(CHOICES):
        with Image.open(OUTPUT/choice["file"]) as figure:
            board.paste(figure.resize((900,506),Image.Resampling.LANCZOS),((i//3)*900,(i%3)*506))
    board.save(OUTPUT/"六图总览.png",optimize=True)


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = json.loads((SOURCE/"cases.json").read_text(encoding="utf-8"))
    cases = {r["image_id"]:r for r in rows}
    diagnostic = json.loads((TEMP/"diagnostic.json").read_text(encoding="utf-8"))
    for choice in CHOICES:
        image_id = choice["id"]
        if choice["task"] == "分割":
            category = choice["class"]
            original, newer = (diagnostic[image_id][name]["class_masks"][category] for name in ("E21", "E27"))
            verb = "降到" if newer["fn"] < original["fn"] else "增到"
            choice["evidence"] = (
                f"比较同一{CN[category]}类别。IoU 从 {original['iou']:.4f} 变为 {newer['iou']:.4f}，"
                f"漏分像素从 {original['fn']:,} {verb} {newer['fn']:,}。"
            )
        render(choice,cases[image_id],diagnostic[image_id])
    overview()
    gallery()
    print(f"Verified and rendered {len(CHOICES)} genuine paired figures in {OUTPUT}")


if __name__ == "__main__":
    main()
