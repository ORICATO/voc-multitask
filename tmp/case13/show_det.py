import json
from pictures import *

FILENAME="02_目标检测_框与匹配.png"
PICKS=["2009_003961","2010_002811"]
def detection_gallery():
    results=json.loads((WORK/"det.json").read_bytes())
    cases=[next(r for r in results["changes"] if r["id"]==key) for key in PICKS]
    canvas=plate("目标检测：框的位置和置信度，哪一项改变了匹配",
                 "绿色为选中目标的标注框，金色为模型候选框。展示阈值为同类框分数 ≥ 0.50 且 IoU ≥ 0.50。低分候选也画出供核查。",772)
    d=ImageDraw.Draw(canvas)
    for ix,r in enumerate(cases):
        top=105+ix*326
        block(canvas,top,318)
        better=r["direction"]=="improved"
        grade="漏检 → 命中" if better else "命中 → 漏检"
        split="留出集" if r["split"]=="hold" else "开发集"
        txt(d,(31,top+11),f"{r['id']}   {ZH[r['cls']]}   ·   {grade}",25,UP if better else DOWN,True)
        txt(d,(canvas.width-110,top+16),split,20,MUTED)
        source=original(r["id"])
        for j,(key,title) in enumerate([(None,"真实标注"),("baseline","基线 · 原生推理"),("joint","原权重 · 联合推理"),("best","最优 · 权重编辑＋联合推理")]):
            px=30+j*344; w=327
            txt(d,(px,top+50),title,19,INK,True)
            shown=draw_box(source,r["gt_box"],"#22e2af",4)
            if key and r[key]["box"]:
                shown=draw_box(shown,r[key]["box"],"#ffb637",3)
            paste_fit(canvas,shown,(px,top+77,w,189))
            if key:
                obj=r[key]
                stat="命中" if obj["hit"] else "漏检"
                s="无同类候选" if obj["score"] is None else f"分数 {obj['score']:.3f}   IoU {obj['iou']:.3f}"
                txt(d,(px,top+277),stat,19,UP if obj["hit"] else DOWN,True)
                txt(d,(px+61,top+277),s,18,INK)
            else:
                txt(d,(px,top+277),"该实例标注为"+ZH[r["cls"]],18,MUTED)
    OUT.mkdir(exist_ok=True)
    canvas.save(OUT/FILENAME,optimize=True)

if __name__=="__main__":
    detection_gallery()
