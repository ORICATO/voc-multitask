"""Render fixed results only. The examples below are chosen after model locking, never for model selection."""
import base64,csv,json
from pathlib import Path
import numpy as np
from PIL import Image
from settings import ROOT,ids,image_path,annotation,area512,read,digest,ZH,original_policy
from protocol import foreground,seg_target
from val_metrics import overlaps,match_one_image,mask_scores,average_f1,ap_for_boxes
from paired import OUT,load
KEYS=['J','A','B','C','F','V_R']
def table(p):
    with p.open(encoding="utf-8-sig") as src:return list(csv.DictReader(src))
def b64(c):return base64.b64encode(c).decode("ascii")
def bits(x):return b64(np.packbits(x.ravel()).tobytes())
def make_examples(records,names,truth,keep):
    candidates=[]
    for i in keep:
        sid=names[i];g=truth[i]
        sims={};pairs={};masks={}
        for k,r in records.items():
            det=r['det'][i]
            sims[k]=overlaps(g["boxes"].astype(float),det["boxes"].astype(float))*(g["labels"][:,None]==det["labels"])
            for cutoff in (.50,.75):pairs[k,cutoff]=match_one_image(det,g,cutoff)
            masks[k]=mask_scores(r['mat'][i])[1]
        for j,c in enumerate(g["labels"]):
            if area512(g["boxes"],g["shape"])[j]<20**2:continue
            for cut in (.5,.75):
                dets={}
                for k,r in records.items():
                    a=np.flatnonzero(pairs[k,cut]==j)
                    sim=sims[k][j]
                    q=int(a[0]) if len(a) else int(sim.argmax()) if sim.max(initial=0)>0 else None
                    pred=r["det"][i]
                    dets[k]=dict(iou=float(sim[q]) if q is not None else 0.,hit=bool(len(a)),ref=pred["boxes"][q].tolist() if q is not None else None,
                                 score=float(pred["scores"][q]) if q is not None else 0.)
                if len({v["hit"] for v in dets.values()})>1:
                    candidates.append(dict(sid=sid,kind="det",label=ZH[c-1],threshold=cut,gt=g["boxes"][j].tolist(),models=dets))
        for c,cn in enumerate(ZH,1):
            area=int(records["C"]["mat"][i,c].sum())
            if area<4000:continue
            info={k:dict(iou=float(x[c])) for k,x in masks.items()}
            candidates.append(dict(sid=sid,kind="mask",label=cn,channel=c,models=info))
    chosen=[];used=set()
    for kind in ["det","mask"]:
        for a,b in [('C','B'),('B','A'),('C','J'),('A','J'),('C','V_R')]:
            for sign in [1,-1]:
                pool=[]
                for x in candidates:
                    if x["kind"]!=kind or x["sid"] in used:continue
                    pa=x["models"][a];pb=x["models"][b]
                    shift=(pa["iou"]-pb["iou"])*sign
                    if kind=='det':
                        if (int(pa["hit"])-int(pb["hit"]))*sign!=1 or shift<=.01:continue
                        supported=pa if sign>0 else pb
                        score=shift+.38*min(.65,supported["score"])
                    else:
                        if shift<=.005:continue
                        score=shift
                    pool.append((score,x))
                if not pool:continue
                _,x=max(pool,key=lambda p:p[0])
                used.add(x["sid"])
                x.update(first=b,second=a,sign=sign)
                if kind=="mask":
                    ref=seg_target(x['sid']);valid=ref!=255;c=x["channel"]
                    x["gt"]=bits(ref==c)
                    for k,u in x["models"].items():
                        with Image.open(OUT/"masks"/k/(x["sid"]+".png")) as im:pred=(np.array(im)==c)&valid
                        correct=pred&(ref==c)
                        assert abs(float(correct.sum()/max(1,(pred|(ref==c)).sum()))-u["iou"])<1.e-10
                        u["mask"]=bits(pred)
                x["jpeg"]=b64(image_path(x["sid"]).read_bytes())
                chosen.append(x)
    return chosen

def assemble():
    lock=read(ROOT/"方案锁定.json")
    assert digest(ROOT/"方案锁定.json")==read(OUT/"checks.json")["lock"]
    record=read(OUT/"scores.json")
    assert record["n"]==315 and record["single_backbone_verified"]
    names=ids("validation")
    truth=[annotation(n) for n in names];cl=foreground(names)
    data={k:load(k) for k in KEYS}
    categories={}
    for group in ['validation','development','review']:
        part=set(ids(group));idx=[i for i,n in enumerate(names) if n in part]
        categories[group]={}
        for k,p in data.items():
            seg=mask_scores(p["mat"][idx].sum(0))[1]
            f=average_f1(p['cl'][idx],cl[idx])
            ap,strict=[ap_for_boxes([p['det'][i] for i in idx],[truth[i] for i in idx],t) for t in (.5,.75)]
            categories[group][k]=[dict(category=title,F1=f[j],AP50=ap[j],AP75=strict[j],IoU=seg[j+1]) for j,title in enumerate(ZH)]
            for arr,key in [(f,"macro_f1"),(ap,"AP50"),(strict,"AP75"),(seg,"mIoU")]:
                assert abs(float(arr.mean())-record["scores"][k][group][key])<1e-10
    examples=make_examples(data,names,truth,idx)
    assert all(x['sid'] in set(ids("review")) for x in examples)
    settings=read(ROOT/"C.json")
    thresholds=table(ROOT/'thresholds_dev.csv')
    return dict(scores=record['scores'],per=categories,examples=examples,ci=table(OUT/"配对重采样.csv"),
        pairs=table(OUT/"框匹配变化.csv"),audit=read(OUT/"交付核验.json"),thresholds=thresholds,
        selection={k:read(ROOT/(k+".json"))["checks"] for k in ("S","Plus","C")},timing=lock["training"],
        epochs=settings["epochs"],lock=digest(ROOT/"方案锁定.json"),model=digest(ROOT/"E21-ABC.pth"))
def report():
    s=assemble()
    tem=Path(__file__).with_name("compare.html").read_text(encoding="utf8")
    assert tem.count("__ABC_JSON__")==1
    data=json.dumps(s,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/")
    path=ROOT/"E21三组迁移实验.html"
    path.write_text(tem.replace("__ABC_JSON__",data),encoding="utf8")
    print("report",len(s["examples"]),path.stat().st_size,"bytes")
if __name__=="__main__":report()
