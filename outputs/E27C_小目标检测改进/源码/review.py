"""Evaluate already-frozen candidates. No search or training. Cached predictions only."""
import numpy as np
from settings import ids,annotation,ROOT,WORK,area512,digest,read,write,NAMES,ZH
from measure import getset,cached,metrics,quick,reference
from val_metrics import save_csv,match_one_image,ap_for_boxes
from scale_score import extend
def locked():
    path=ROOT/"模型参数"/"locked.json"
    assert digest(path)==(ROOT/"frozen.sha256").read_text(encoding="ascii").strip()
    return read(path)
def predict_cached(spec,refs,names):
    return [extend(r,cached(spec["source"],i),cached("raw",i) if spec["method"] in ("uniform","mix","residual") else None,
                   spec["method"],spec["ranking"],spec["params"]) for r,i in zip(refs,names)]
def assess():
    manifest=locked()
    names,refs,gt=getset("validation")
    idx={k:np.flatnonzero(np.isin(names,ids(k))) for k in ("development","review","validation")}
    all_det={"C":[reference(r) for r in refs]}
    rows=[];items=[];scores={}
    baseline=read(ROOT/"C_metrics.json")
    f1=baseline["macro_f1"];iou=baseline["mIoU"]
    for key in ["C"]+list(manifest["plans"]):
        if key!="C":
            all_det[key]=predict_cached(manifest["plans"][key],refs,names)
        scores[key]={}
        for split,index in idx.items():
            ds=[all_det[key][i] for i in index];gs=[gt[i] for i in index]
            result=metrics(ds,gs,verify=split=="validation")
            if split=="development" and key!="C":
                for metric,value in manifest["plans"][key]["dev"].items():
                    assert abs(result[metric]-value)<1e-10,(key,metric,result[metric],value)
            if split=="validation":
                result.update(macro_f1=f1,mIoU=iou,mean=(f1+iou+result["AP50"])/3,
                              export_mean=(f1+iou+result["integer_AP50"])/3)
            scores[key][split]=result
            quick(key+" "+split,result)
            rows.append(dict(recipe=key,split=split,**result))
    assert abs(scores["C"]["validation"]["AP50"]-.8356277001217984)<1.e-10
    for i,(sid,g) in enumerate(zip(names,gt)):
        small=area512(g["boxes"],g["shape"])<32**2
        if not small.any():continue
        for j in np.flatnonzero(small):
            row=dict(ID=sid,subset="开发" if i in idx["development"] else "复核",instance=j+1,category=ZH[g["labels"][j]-1],
                     equivalent_side=round(np.sqrt(float(area512(g["boxes"],g["shape"])[j])),3))
            for key,ds in all_det.items():
                m=match_one_image(ds[i],g)
                hit=np.flatnonzero(m==j)
                row[key+"_hit"]=int(len(hit)>0)
                row[key+"_score"]=float(ds[i]['scores'][hit[0]]) if len(hit) else ""
            items.append(row)
    cats=[]
    for key,ds in all_det.items():
        ap=ap_for_boxes(ds,gt);ap75=ap_for_boxes(ds,gt,threshold=.75)
        for j,c in enumerate(ZH):
            n=[r for r in items if r["category"]==c]
            cats.append(dict(recipe=key,category=c,AP50=ap[j],AP75=ap75[j],small=len(n),
                     small_hits=sum(r[key+"_hit"] for r in n)))
    save_csv(ROOT/"方案分组评估.csv",rows)
    save_csv(ROOT/"小目标逐项对照.csv",items)
    save_csv(ROOT/"逐类检测指标.csv",cats)
    write(ROOT/"review.json",scores)
    for k in ("S","T","L"):
        base=scores[k]["validation"]
        print(k,{q:base[q] for q in ["sRecall","small_tp50","small_tp25","small_fp25","others","dense_hit","fp10","mean"]})
    return all_det
if __name__=="__main__":assess()
