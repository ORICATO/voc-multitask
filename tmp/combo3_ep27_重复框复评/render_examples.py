import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from voc_kd_inputs.metrics import box_iou


NAMES = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()
TITLE = {"base": "现有基线", "hard055": "前置硬 NMS 0.55", "hard050": "前置硬 NMS 0.50",
         "post055": "末端去重 0.55", "rank_hard060": "先重评分再硬 NMS", "rank_soft060": "先重评分再 Soft-NMS"}


def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc", size)


def make_boxes(det, truth):
    boxes = np.asarray(det["boxes"]).reshape(-1,4)
    if "scores" not in det:
        return [(b,NAMES[label-1],"#90efbf") for b,label in zip(boxes,det["labels"],strict=True)]
    s = np.asarray(det["scores"])
    labels = np.asarray(det["labels"])
    gt_labels = np.asarray(truth["labels"])
    order = np.argsort(-s,kind="stable")
    order = order[s[order]>=.5]
    with_gt = box_iou(boxes[order],truth["boxes"])
    with_gt[labels[order,None]!=gt_labels[None,:]] = -1
    taken = set()
    result = []
    for i, overlap in zip(order,with_gt,strict=True):
        j = int(overlap.argmax()) if len(overlap) else -1
        if j != -1 and overlap[j]>=.5 and j not in taken:
            taken.add(j)
            color, prefix = "#89e3f7",""
        elif j != -1 and overlap[j]>=.5:
            color, prefix = "#ffb17a","重复 "
        else:
            color, prefix = "#facc56","误报 "
        result.append((boxes[i],f"{prefix}{NAMES[labels[i]-1]} {s[i]:.2f}",color))
    return result


def draw_boxes(original, boxes):
    image = ImageOps.contain(original,(384,243),Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(image)
    sx, sy = image.width/original.width, image.height/original.height
    marks, occupied = [], []
    for (a,b,c,d),label,color in boxes:
        x1,y1,x2,y2 = round(a*sx),round(b*sy),min(image.width-1,round(c*sx)),min(image.height-1,round(d*sy))
        pen.rectangle((x1,y1,x2,y2),outline=color,width=2)
        marks.append((label,color,x1,y1))
    for label,color,x,y in marks:
        f = font(12,True)
        w = int(pen.textlength(label,font=f))+7
        x = max(0,min(x,image.width-w))
        for offset in (-17,0,17,-34,34,51):
            top = max(0,min(y+offset,image.height-17))
            right,bottom = x+w,top+16
            if any(x<r and right>l and top<b and bottom>t for l,t,r,b in occupied):
                continue
            occupied.append((x,top,right,bottom))
            pen.rectangle((x,top,right,bottom),fill="#132235")
            pen.text((x+3,top),label,font=f,fill=color)
            break
    return image


def main(path, dataset):
    examples = json.loads((path/"example_boxes.json").read_text(encoding="utf-8"))
    with (path/"validation_per_image.csv").open(newline="",encoding="utf-8-sig") as file:
        counts = {(r["image_id"],r["recipe"]):r for r in csv.DictReader(file) if r["mode"]=="joint"}
    ident = "2008_005399"
    rewards = [arm for arm in TITLE if arm!="base" and int(counts[ident,arm]["tp_050"])>=int(counts[ident,"base"]["tp_050"])]
    visual_best = min(rewards,key=lambda arm:(int(counts[ident,arm]["duplicate_fp_050"]),int(counts[ident,arm]["fp_050"])),default="post055")
    choices = [(ident,visual_best),("2009_004455","post055"),("2009_004890","hard050")]
    sheet = Image.new("RGB",(1250,86+3*355+22),"#edf2f7")
    pen=ImageDraw.Draw(sheet)
    pen.text((23,13),"第 27 轮检测框去重对照",font=font(31,True),fill="#152840")
    pen.text((24,57),"联合推理，展示置信度 ≥0.50 的框。蓝色匹配真值，橙色重复，金色其他误报。",
             font=font(16),fill="#415b74")
    captions = []
    for row,(image_id,arm) in enumerate(choices):
        case=examples[image_id]
        y=86+row*355
        pen.rounded_rectangle((18,y,1232,y+343),radius=12,fill="white")
        pen.text((30,y+9), image_id,font=font(21,True),fill="#213652")
        with Image.open(dataset/"trainval/trainval_images"/f"{image_id}.jpg") as raw:
            original=raw.convert("RGB")
        for col,name in enumerate(("GT","base",arm)):
            x=30+col*405
            is_gt=name=="GT"
            pen.text((x,y+41),"标注真值" if is_gt else TITLE[name],font=font(17,True),fill="#213652")
            det=case["truth"] if is_gt else case["joint"][name]
            figure=draw_boxes(original,make_boxes(det,case["truth"]))
            pen.rectangle((x,y+70,x+384,y+312),fill="#e1e9f2")
            sheet.paste(figure,(x+(384-figure.width)//2,y+70+(243-figure.height)//2))
            if is_gt:
                caption=f"标注目标 {len(det['labels'])} 个"
            else:
                s=counts[image_id,name]
                caption=f"匹配 {s['tp_050']}  漏检 {s['fn_050']}  误报 {s['fp_050']}  其中重复 {s['duplicate_fp_050']}"
            pen.text((x,y+318),caption,font=font(15),fill="#314c66")
        captions.append({"image":image_id,"variant":arm})
    sheet.save(path/"去重前后对照.png",optimize=True)
    (path/"shown_examples.json").write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Three actual paired examples plotted.")


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
