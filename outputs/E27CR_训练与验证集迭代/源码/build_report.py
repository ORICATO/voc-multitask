"""One self-contained local validation viewer. Embeds unchanged validation JPEGs and computed overlays."""
import base64,csv,json
from pathlib import Path
import numpy as np
from PIL import Image
from inspect_r import OUT,box_cases,seg_cases,load
from rstudy import ROOT,ZH,image_path,seg_target,ids,protocol,read,digest
from val_metrics import mask_scores
DETECTION=[
 ("2010_001131",1,.75,"餐桌的预测框更贴近标注，两版在 0.50 展示阈值下都可见。"),
 ("2008_003034",1,.50,"原框略低于 0.50 的展示阈值且位置偏移。新框同时跨过置信度与匹配门槛，IoU 仅略高于 0.50。"),
 ("2010_000372",3,.50,"汽车从漏检变成高重合度匹配，但分数仍偏低。把展示阈值切到 0.50 就会看不到这个框。"),
 ("2009_003815",1,.75,"盆栽在两版中都能找到。更准确的定位使它通过了严格匹配。"),
 ("2008_005214",1,.50,"旧框分数高却偏离了盆栽。新匹配框贴近标注，但分数只有约 0.11。"),
 ("2008_002241",2,.50,"场景中有多人。高 IoU 候选可能已优先匹配另一位，R 补充的低分框才与标注目标配对。"),
 ("2010_001849",1,.75,"改动使椅子的框偏离标注。新框仍通过 IoU 0.50，未通过更严格的 0.75。"),
 ("2008_005945",2,.75,"餐桌的置信度变化很小，定位却变差了。"),
 ("2010_002032",5,.50,"椅子仍然漏检。高置信度不足以保证位置满足评分要求。"),
 ("2010_000588",1,.50,"小瓶子仍然缺少合格的同类框。小目标的原始候选受保护，未得到新的有效定位。")]
SEG=[
 ("2010_003174","沙发","沙发漏分有所缓解，单图 IoU 仍只有约三成。"),
 ("2009_002626","公交车","局部前景补充改善了公交车分割。"),
 ("2008_005197","狗","对比两版的漏分像素，观察新增前景落在何处。"),
 ("2008_000725","自行车","分割轮廓改善与自行车检测 AP50 下降可以同时发生，两个任务独立计分。"),
 ("2009_002415","餐桌","桌面区域有所恢复，仍有较大面积漏分。"),
 ("2008_003034","船","切换到同图的鸟类分割示例，可见收益与误报共存。"),
 ("2008_003034","鸟","该图没有鸟类标注。误分为鸟的背景像素增加，虽然船的分割有所改善。"),
 ("2008_000923","盆栽","该图中将过多背景划入盆栽，前景补充扩大了误分区域。"),
 ("2010_001752","电视","原版轮廓已经较准，新版单图 IoU 出现小幅下降。"),
 ("2008_000015","瓶子","观察背景被误判为前景对 IoU 的影响。")]
def b64(raw):return base64.b64encode(raw).decode("ascii")
def bit(a):return b64(np.packbits(a.ravel()).tobytes())
def table(path):
    with path.open(encoding="utf-8-sig") as src:return list(csv.DictReader(src))
def assemble():
    protocol()
    results=read(OUT/"final.json")
    assert results["selection"]==digest(ROOT/"增量"/"selection.json")
    assert results["n_images"]==results["backbone_images"]==315
    score=results["scores"]
    check=read(ROOT/"单图复核/final.json")
    assert check["checkpoint"]==results["checkpoint"] and check["batch_size"]==1
    assert abs(check["scores"]["R"]["validation"]["mean"]-score["R"]["validation"]["mean"])<1e-6
    examples,_,_,_=box_cases()
    keys=ids("validation")
    dev=set(ids("development"))
    direct={n:i for i,n in enumerate(keys)}
    picks={(u,j,q):txt for u,j,q,txt in DETECTION}
    items={}
    data=[load("S+"),load("R")]
    for d in examples:
        key=(d['id'],d['gt_index'],d['threshold'])
        if d["change"] in ["新增","丢失"] or (d["threshold"]==.5 and d["change"]=="均漏"):
            n=d["id"]
            c=ZH.index(d["label"])+1
            d.update(mode="det",note=picks.get(key,""),featured=key in picks)
            for tag,ds in zip(["old","new"],data):
                det=ds[direct[n]]
                assert len(det["labels"])<=100
                r=d[tag]
                r["others"]=[[*(float(x) for x in det["boxes"][i]),float(det["scores"][i])] for i in np.flatnonzero((det["labels"]==c)&(det["scores"]>=.05)) if i!=r["index"]]
            items[key]=d
    assert len(items)==11+56+16+43 and all(k in items for k in picks)
    first=[items[k] for k in picks]
    masks=[]
    with np.load(OUT/"cm.npz") as db:
        assert db["ids"].tolist()==keys
        for n,label,txt in SEG:
            gt=seg_target(n)
            ok=gt!=255
            c=ZH.index(label)+1
            pos=gt==c
            rec=dict(id=n,part="开发" if n in dev else "复核",label=label,mode="seg",note=txt,gt=bit(pos),ignore=bit(~ok),
                    pixels=int(pos.sum()),featured=True)
            for side,key in zip(("old","new"),("base","both")):
                with Image.open(OUT/key/(n+".png")) as im:pred=np.array(im)==c
                assert gt.shape==pred.shape
                y=ok&pred
                fp=int((y&~pos).sum());fn=int((~y&pos).sum());tp=int((y&pos).sum())
                iou=tp/max(1,tp+fp+fn)
                cm=db[key][direct[n]]
                assert abs(iou-mask_scores(cm)[1][c])<1.e-10
                rec[side]=dict(mask=bit(y),fp=fp,fn=fn,tp=tp,iou=iou)
            rec["change"]="新增" if rec["new"]["iou"]>rec["old"]["iou"] else "丢失"
            masks.append(rec)
    cases=first+masks+[r for k,r in items.items() if k not in picks]
    used=sorted({d["id"] for d in cases})
    assert set(used)<=set(keys) and not set(used)&set(ids("train"))
    pictures={n:b64(image_path(n).read_bytes()) for n in used}
    xml=read(OUT/"XML复验.json")
    assert xml["weights_sha256"]==results["checkpoint"]
    classes=table(OUT/"by_class.csv")
    by={k:{d["category"]:d for d in classes if d["recipe"]==k} for k in ("S+","R")}
    return dict(records=cases,pictures=pictures,by=by,results=score,iterations=table(OUT/"配对重采样.csv"),
               timings=read(OUT/"latency.json"),xml=xml,selection=results['selection'],checkpoint=results["checkpoint"],
               integer=table(OUT/"评分口径拆解.csv"),base=read(ROOT/"开发集基线.json"))
def run():
    data=assemble()
    template=Path(__file__).with_name("report_r.html").read_text(encoding="utf8")
    assert template.count("__REPORT_DATA__")==1
    doc=template.replace("__REPORT_DATA__",json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    dst=ROOT/"验证结果与同图对照.html"
    dst.write_text(doc,encoding="utf8",newline="\n")
    print(dst,len(data["pictures"]),len(data["records"]),dst.stat().st_size)
if __name__=="__main__":run()

