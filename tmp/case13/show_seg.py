import json
from pictures import *

MAIN="03_语义分割_找回与过分割.png"
SAME="04_同一原图_盆栽与沙发.png"
FIRST=[("2010_001367","bicycle"),("2008_000400","bird")]
BOTH=[("2009_001644","pottedplant"),("2009_001644","sofa")]
MIDDLE=ROOT/"跨类别权重编程实验/分割头编辑/output"

def dense(compact):
    arr=np.zeros(21*21,dtype=np.int64)
    arr[compact[0]]=compact[1]
    return arr.reshape(21,21)

def bg_only():
    result={}
    for split in ("hold","dev"):
        for line in (MIDDLE/("selected_"+split+".jsonl")).read_text(encoding="utf-8-sig").splitlines():
            r=json.loads(line)
            result[r["id"]]=dense(r["seg"]["image_and_box"])
    return result

def bg_iou(bg,r):
    mat=bg[r["id"]];c=r["class_id"]
    return float(mat[c,c]/(mat[c,:].sum()+mat[:,c].sum()-mat[c,c]))

def checked_mask(r):
    gt_image=Image.open(r["gt_mask"])
    pal=gt_image.getpalette()
    gt=np.asarray(gt_image)
    masks={}
    dest=OUT/"模型分割掩膜"
    dest.mkdir(exist_ok=True,parents=True)
    for key,suffix in [("base","基线原生"),("joint","原权重联合"),("best","最优配置")]:
        raw=np.asarray(Image.open(r["masks"][key]["path"]))
        valid=gt!=255
        assert raw.shape==gt.shape and int(raw.max())<21
        cm=np.bincount((gt[valid].astype(int)*21+raw[valid]),minlength=441).reshape(21,21)
        c=r["class_id"]
        assert int(cm[c,c])==r[key]["tp"] and int(cm[:,c].sum())==r[key]["pred"] and int(cm[c,:].sum())==r[key]["gt"]
        assert r["masks"][key]["confusion_difference"]==0
        mask=Image.fromarray(raw).convert("P")
        if pal: mask.putpalette(pal)
        path=dest/(r["id"]+"_"+suffix+".png")
        mask.save(path,optimize=True)
        with Image.open(path) as check: assert np.array_equal(np.asarray(check),raw)
        masks[key]=raw
    return gt,masks

def gallery(rows,pairs,title,note,filename):
    canvas=plate(title,note,778)
    d=ImageDraw.Draw(canvas)
    for i,pair in enumerate(pairs):
        r=rows[pair]
        top=106+328*i
        block(canvas,top,316)
        cls=ZH[r["cls"]]
        txt(d,(33,top+11),f"{r['id']}   {cls}",25,UP if r["delta"]>0 else DOWN,True)
        split="留出集" if r["split"]=="hold" else "开发集"
        txt(d,(canvas.width-110,top+16),split,20,MUTED)
        gt,masks=checked_mask(r)
        src=original(r["id"]);void=gt==255;c=r["class_id"]
        for j,(key,label) in enumerate([("img","课程原图"),("gt","人工标注"),("base","基线 · 原生"),("joint","原权重 · 联合"),("best","最优 · 编辑＋联合")]):
            x=31+j*277
            txt(d,(x,top+53),label,19,INK,True)
            displayed=src if key=="img" else mask_color(src,(gt if key=="gt" else masks[key])==c,void)
            paste_fit(canvas,displayed,(x,top+84,251,177))
            if key in masks:
                txt(d,(x,top+275),f"该类 IoU  {r[key]['iou']:.3f}",20,INK,True)
            elif key=="gt":
                txt(d,(x,top+275),"青色 = "+cls,18,MUTED)
    canvas.save(OUT/filename,optimize=True)

def main():
    cases=json.loads((WORK/"seg.json").read_bytes())["cases"]
    rows={(r["id"],r["cls"]):r for r in cases}
    for r in cases: checked_mask(r)
    note="青色只标出本行指定类别；浅灰为标注忽略区。IoU 是预测与标注交集占并集的比例，越高表示二者越吻合。"
    gallery(rows,FIRST,"语义分割：自行车轮廓得到补全，鸟的掩膜扩到了背景",note,MAIN)
    gallery(rows,BOTH,"同一张留出图：盆栽分得更完整，沙发掩膜超出了标注",note,SAME)

if __name__=="__main__": main()
