"""Create paired images with the same display cutoff and verified target matching."""
import html
import json
import sys
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw


WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "tmp" / "E21与E27_精选同图对照"))
from render_selected import boxed, font, wrapped


ROOT = WORKSPACE / "outputs" / "combo3_ep27_NMS050"
OUTPUT = ROOT / "同图对比"
NAMES = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()
TITLE = {
    "2011_003066": "密集场景少了 2 个重复框",
    "2011_003114": "重复框清零，同时多匹配 2 个目标",
    "2011_001714": "人和狗的重复框都去掉了",
    "2010_005705": "原来匹配的船未达到置信度门槛",
    "2010_004763": "桌下两把椅子出现新漏检",
    "2009_004455": "高分偏位车框留下，正确车框漏检",
}


def ground_boxes(case):
    results = []
    lost = set(case["lost_targets"])
    gained = set(case["gained_targets"])
    for i, (box, cls) in enumerate(zip(case["gt_boxes"], case["gt_labels"], strict=True)):
        focus = i in lost or i in gained
        results.append((box, "#ff88ad" if i in lost else "#9be9c1", NAMES[cls-1], focus, False))
    return results


def model_boxes(case, arm):
    rows = []
    for box in case["comparisons"][arm]["annotations"]:
        status = box["status"]
        color, prefix = {"hit": ("#8adaff", ""), "duplicate": ("#ffae79", "重复 "),
                         "other": ("#ffd36a", "误报 ")}[status]
        focus = status == "duplicate" or (arm == "base" and box["gt"] in case["lost_targets"])
        label = f"{prefix}{NAMES[box['class_id']-1]} {box['score']:.2f}"
        rows.append((box["box"],color,label,focus,False))
    if arm == "hard050":
        for i in case["lost_targets"]:
            rows.append((case["gt_boxes"][i], "#ff88ad", f"新漏 {NAMES[case['gt_labels'][i]-1]}", True, True))
    return rows


def evidence(case):
    old, new = (case["comparisons"][name] for name in ("base","hard050"))
    if case["direction"] == "gain":
        last = f"全部输出框 {old['box_total']} → {new['box_total']}。"
        return (f"重复误报 {old['duplicates']} → {new['duplicates']} 个，"
                f"正确匹配 {old['tp']} → {new['tp']} 个。{last}")
    scores = []
    for i in case["lost_targets"]:
        a = old["best_score_by_target"][i]
        b = new["best_score_by_target"][i]
        after = f"{b:.3f}" if b is not None else "无合格框"
        assert a >= .50 and (b is None or b < .50)
        scores.append(f"{NAMES[case['gt_labels'][i]-1]} {a:.3f} → {after}")
    return f"可匹配真值框的最高分  {'、'.join(scores)}。新设置下低于 0.50 的框未显示。"


def name_for(case):
    direction = "重复框减少" if case["direction"] == "gain" else "新增漏检"
    return f"{direction}_{case['image_id']}.png"


def render(case):
    gain = case["direction"] == "gain"
    status = "#137966" if gain else "#a14155"
    board = Image.new("RGB",(1600,900),"#f3f6fa")
    pen = ImageDraw.Draw(board)
    pen.text((59,26),"重复框减少" if gain else "新增漏检",font=font(25,True),fill=status)
    pen.text((57,68),TITLE[case["image_id"]],font=font(43,True),fill="#142b42")
    label = "315 张验证集" if case["split"]=="validation" else "700 张测试集"
    pen.text((59,130),f"{case['image_id']}  ·  {label}  ·  第 27 轮联合推理，展示置信度 ≥ 0.50 的框",
             font=font(22),fill="#49617a")
    with Image.open(case["path"]) as item:
        raw=item.convert("RGB")
    for col,(name,arm) in enumerate((("标注真值","GT"),("修改前  NMS 0.60","base"),("修改后  NMS 0.50","hard050"))):
        x=55+col*505
        pen.rounded_rectangle((x,178,x+480,714),radius=15,fill="white",outline="#cfdce8",width=1)
        pen.text((x+15,192),name,font=font(25,True),fill="#142b42")
        boxes=ground_boxes(case) if arm=="GT" else model_boxes(case,arm)
        picture=boxed(raw,boxes)
        pen.rounded_rectangle((x+15,231,x+464,567),radius=5,fill="#e7edf3")
        board.paste(picture,(x+15+(450-picture.width)//2,231+(337-picture.height)//2))
        if arm=="GT":
            line=f"标注目标 {len(case['gt_boxes'])} 个"
            note="粉框标出新增漏检的目标" if case["lost_targets"] else "绿框为标注位置"
        else:
            row=case["comparisons"][arm]
            line=f"正确匹配 {row['tp']}   漏检 {row['fn']}   误报 {row['fp']}"
            note=f"其中重复误报 {row['duplicates']} 个"
        wrapped(pen,(x+15,585),line,24,446,fill="#142b42")
        wrapped(pen,(x+15,635),note,21,446,fill=status)
    pen.rounded_rectangle((55,739,1545,868),radius=13,fill="#eaf0f6")
    wrapped(pen,(76,752),evidence(case),24,1440,fill="#142b42")
    wrapped(pen,(76,826),"蓝框匹配真值，橙框重复，黄框为其他误报，粉色虚线标出新漏掉的真值。",18,1440,fill="#49617a")
    path=OUTPUT/name_for(case)
    board.save(path,optimize=True)
    return path


def gallery(cases):
    style = """*{box-sizing:border-box}body{margin:0;background:#f1f5f9;color:#142b42;font-family:Microsoft YaHei,Arial,sans-serif}
    main{max-width:1180px;margin:auto;padding:28px}h1{font-size:30px;margin:0 0 12px}p{line-height:1.55}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}
    article{background:white;border:1px solid #d5e0eb;border-radius:10px;overflow:hidden}
    article img{display:block;width:100%;height:auto}article h3,article p{margin:12px 15px}
    article h3{font-size:17px}article p{font-size:14px;color:#405c75}a{color:#145d90}
    h2{margin:26px 0 10px}"""
    sections=[]
    for direction,title in (("gain","重复框减少"),("loss","新增漏检")):
        cards=[]
        for case in cases:
            if case["direction"]!=direction:
                continue
            ref=quote(name_for(case))
            heading=TITLE[case["image_id"]]
            cards.append(f'<article><a href="{ref}"><img src="{ref}" alt="{html.escape(heading)}"></a>'
                         f'<h3>{case["image_id"]} · {html.escape(heading)}</h3><p>{html.escape(evidence(case))}</p></article>')
        sections.append(f'<h2>{title}</h2><section class="cards">{"".join(cards)}</section>')
    (OUTPUT/"同图对比图集.html").write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1"><title>NMS 0.60 与 0.50 同图对比</title>
      <style>{style}</style></head><body><main>
      <h1>NMS 0.60 与 0.50 同图对比</h1>
      <p>第 27 轮权重、512 输入、联合掩膜重评分系数 0.50 均相同。图中只画置信度 ≥0.50 的输出框，可点击查看大图。</p>
      <p><a href="六图总览.png">查看六图总览</a> · <a href="../scores.csv">查看 NMS 0.50 双测的测试集成绩</a></p>
      {"".join(sections)}</main></body></html>""",encoding="utf-8")


def main():
    OUTPUT.mkdir(exist_ok=True)
    result=json.loads(Path(__file__).with_name("paired_examples.json").read_text(encoding="utf-8"))
    metrics=json.loads((ROOT/"metrics.json").read_text(encoding="utf-8"))
    assert result["sha256"] == metrics["sha256"]
    assert metrics["inference_policy"] == {"nms_iou":.50,"box_mask_alpha":.50}
    by_id={case["image_id"]:case for case in result["examples"]}
    order=("2011_003066","2011_001714","2011_003114","2010_005705","2010_004763","2009_004455")
    cases=[by_id[image_id] for image_id in order]
    overview=Image.new("RGB",(1800,1518),"#f3f6fa")
    for i,case in enumerate(cases):
        with Image.open(render(case)) as picture:
            overview.paste(picture.resize((900,506),Image.Resampling.LANCZOS),((i//3)*900,(i%3)*506))
    overview.save(OUTPUT/"六图总览.png",optimize=True)
    gallery(cases)
    print("Six paired figures and gallery written.",flush=True)


if __name__ == "__main__":
    main()
