"""Create the self-contained comparison page from the locked full validation run."""
import base64,json,csv
from pathlib import Path
import numpy as np
from PIL import Image
from settings import ROOT,ZH,image_path,ids,read,annotation
from protocol import seg_target,mask_scores
from val_metrics import match_one_image,overlaps,save_csv
from compare_results import load,OUT

def encoded(mask):
    return base64.b64encode(np.packbits(mask.ravel(),bitorder="little").tobytes()).decode("ascii")

def cases():
    names=ids("validation")
    review=set(ids("review"))
    truth=[annotation(n) for n in names]
    predictions={n:load(n) for n in ["S","S+","Loc"]}
    images={};rows=[]
    def include(s):
        if s not in images:
            images[s]=dict(split="复核" if s in review else "开发",photo=base64.b64encode(image_path(s).read_bytes()).decode("ascii"))
    for i,(sid,g) in enumerate(zip(names,truth)):
        ds={k:a[i] for k,a in predictions.items()}
        for crit in [.75,.50]:
            matches={k:match_one_image(v,g,crit) for k,v in ds.items()}
            for j,label in enumerate(g["labels"]):
                init=j in matches["S"];fine=j in matches["S+"]
                if init==fine:continue
                kind=("定位" if crit==.75 else "检测")+("改善" if fine else "退步")
                group=dict(id=sid,kind=kind,label=ZH[label-1],threshold=crit,ref=g["boxes"][j].tolist(),members={})
                for k,v in ds.items():
                    ov=overlaps(g["boxes"][[j]].astype(float),v["boxes"].astype(float))[0]*(label==v["labels"])
                    m=matches[k]
                    if j in m:idx=np.flatnonzero(m==j)[0]
                    else:idx=int(ov.argmax())
                    group["members"][k]=dict(box=v["boxes"][idx].tolist() if ov[idx]>0 else None,
                        iou=float(ov[idx]),score=float(v["scores"][idx]) if ov[idx]>0 else 0.,hit=bool(j in m))
                include(sid);rows.append(group)
    rows.sort(key=lambda t:(t["kind"],-abs(t["members"]["S+"]["iou"]-t["members"]["S"]["iou"])))
    with np.load(OUT/"cm.npz") as db:
        maps={k:db[k] for k in ("S","fusion")}
    sta={k:mask_scores(maps[k])[1] for k in maps}
    diff=sta["fusion"]-sta["S"]
    ii,jj=np.where((maps["S"].sum(-1)>=3500)&(np.arange(21)[None,:]!=0))
    ranked=sorted(zip(diff[ii,jj],ii,jj))
    for k,i,j in ranked[-8:][::-1]+ranked[:6]:
        sid=names[i];include(sid)
        tg=seg_target(sid)
        item=dict(id=sid,label=ZH[j-1],kind="分割改善" if k>0 else "分割退步",ref=encoded(tg==j),ignore=encoded(tg==255),members={})
        for name,f in [("S","S"),("S+","fusion")]:
            with Image.open(OUT/f/(sid+".png")) as file:mask=np.array(file)
            item["members"][name]=dict(map=encoded(mask==j),iou=float(sta[f][i,j]))
        rows.append(item)
    assert sum(r["kind"]=="定位改善" for r in rows)==11
    assert sum(r["kind"]=="定位退步" for r in rows)==4
    return images,rows

def run():
    images,records=cases()
    scores=read(OUT/"final.json")["scores"]
    with (OUT/"by_class.csv").open(encoding="utf-8-sig") as src:
        classes=list(csv.DictReader(src))
    byclass=[]
    for category in ZH:
        q={row["recipe"]:row for row in classes if row["category"]==category}
        byclass.append({"类别":category,**{f"{key}_{m}":float(q[key][m]) for key in ["S","S+","Loc"] for m in ["AP50","AP75","IoU"]}})
    save_csv(OUT/"逐类对照.csv",byclass)
    payload=json.dumps(dict(images=images,cases=records,scores=scores,classes=byclass),ensure_ascii=False,separators=(',',':'))
    page=Path(__file__).with_name("report.html").read_text(encoding="utf8")
    (ROOT/"验证结果与原图对照.html").write_text(page.replace("__DATA__",payload),encoding="utf8")
    print("Source images",len(images),"cases",len(records),flush=True)
if __name__=="__main__":run()

