"""Build a self-contained validation-only dashboard from the exported model replay."""
from pathlib import Path
import base64,csv,json
import numpy as np
from settings import ROOT,ZH,ids,annotation,image_path,area512,read
from paired_stats import predictions
from val_metrics import match_one_image,overlaps,save_csv

def data():
    pics={};cases=[];false=[]
    names=ids("validation")
    review=set(ids("review"))
    truth=[annotation(n) for n in names]
    records={k:predictions(k) for k in ("C","S")}
    series={k:[] for k in records}
    flips=[]
    for i,(sid,g) in enumerate(zip(names,truth)):
        tiny=area512(g["boxes"],g["shape"])<32**2
        scene={"split":"复核" if sid in review else "开发","shape":g["shape"],"GT":g["boxes"].tolist(),"labels":[ZH[k-1] for k in g["labels"]]}
        baseline_fp=set()
        found={}
        for k in ("C","S"):
            r=records[k][i]
            links=match_one_image(r,g)
            rows=[]
            for j,(b,c,s,m) in enumerate(zip(r["boxes"],r["labels"],r["scores"],links)):
                series[k].append((float(s),int(m>=0),int(m>=0 and tiny[m])))
                rows.append([*map(float,b),ZH[c-1],float(s),int(m)])
                if m<0 and s>=.50:
                    key=(int(c),float(s))
                    if k=="C":baseline_fp.add(key)
                    elif key not in baseline_fp:
                        false.append(dict(kind="新增误报",id=sid,box=b.tolist(),c=ZH[c-1],obj=-1,j=j,sort=float(s)))
            scene[k]=rows
            found[k]={int(m):float(r["scores"][j]) for j,m in enumerate(links) if m>=0}
        for j in np.flatnonzero(tiny):
            a=found["C"].get(j);b=found["S"].get(j)
            if a is None and b is not None:kind="新增命中"
            elif a is None:kind="仍漏检"
            elif b is None:kind="新增漏检"
            else:kind="持续命中"
            cases.append(dict(kind=kind,id=sid,box=scene["GT"][j],c=scene["labels"][j],obj=int(j),sort=(b or 0)))
            flips.append({"图像":sid,"目标":j+1,"部分":scene["split"],"类别":scene["labels"][j],"结果":kind,
                          "C匹配分":a if a is not None else "","S匹配分":b if b is not None else ""})
        if tiny.any() or any(r["id"]==sid for r in false):
            scene["image"]=base64.b64encode(image_path(sid).read_bytes()).decode()
            pics[sid]=scene
    cases.sort(key=lambda t:(["新增命中","持续命中","仍漏检","新增漏检"].index(t["kind"]),-t["sort"]))
    cases+=sorted(false,key=lambda t:-t["sort"])
    assert len(cases)==42 and len(false)==9
    save_csv(ROOT/"小目标准确匹配.csv",flips)
    stats=[]
    for threshold in range(101):
        row={"展示阈值":threshold/100}
        for key in series:
            s,h,sh=np.array(series[key]).T
            keep=s>=threshold/100
            row.update({key+"小目标命中":int(sh[keep].sum()),key+"全部命中":int(h[keep].sum()),
                        key+"误报":int((h[keep]==0).sum()),key+"展示框":int(keep.sum())})
        stats.append(row)
    save_csv(ROOT/"展示阈值对照.csv",stats)
    return dict(pics=pics,cases=cases,stats=stats,scores=read(ROOT/"review.json"))
if __name__=="__main__":
    page=Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    (ROOT/"小目标检测对照.html").write_text(page.replace("__PAYLOAD__",json.dumps(data(),ensure_ascii=False,separators=(',',':'))),encoding="utf-8")

