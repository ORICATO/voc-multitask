"""Paired validation diagnostics. Reads only frozen outputs and validation labels.
No parameter or model update. The foreground-class IoUs below are image-level, not mIoU."""
from collections import Counter
import csv
from rstudy import *
from analysis_r import OUT,load
from measure import integer

def det_detail(d,g,threshold):
    ix=match_one_image(d,g,threshold)
    iou=overlaps(g["boxes"].astype(float),d["boxes"].astype(float))
    valid=g["labels"][:,None]==d["labels"]
    sim=iou*valid
    records=[]
    for j,c in enumerate(g["labels"]):
        pos=np.flatnonzero(ix==j)
        matched=bool(len(pos))
        fallback=sim[j].max(initial=0)
        if matched:k=int(pos[0])
        else:k=int(sim[j].argmax()) if fallback>0 else None
        reason="命中" if matched else "一对一匹配竞争" if fallback>=threshold else "同类框接近" if fallback>=threshold-.2 else "其他类别达标" if iou[j].max(initial=0)>=threshold else "缺少接近的框"
        records.append(dict(hit=matched,score=float(d['scores'][k]) if k is not None else 0.,
            iou=float(sim[j,k]) if k is not None else 0.,best=float(fallback),reason=reason,
            index=k,box=d["boxes"][k].tolist() if k is not None else None))
    return records,ix,sim,iou

def box_cases():
    ns=ids("validation")
    data=[load(x) for x in ("S+","R")]
    dev=set(ids("development"))
    out=[];errors=[];total=Counter();classes=Counter()
    for i,n in enumerate(ns):
        gt=annotation(n)
        sizes=area512(gt["boxes"],gt["shape"])
        part="开发" if n in dev else "复核"
        for thr in (.5,.75):
            pairs=[]
            for key,rs in zip(("S+","R"),data):
                d=rs[i]
                records,ix,sim,iou=det_detail(d,gt,thr)
                pairs.append(records)
                if thr==.5:
                    for j,rec in enumerate(records):
                        total[(key,"全部候选",rec["reason"])]+=1
                        if not rec["hit"]:classes[(key,ZH[gt["labels"][j]-1])]+=1
                    for lim in (.25,.5):
                        for j in np.flatnonzero((ix<0)&(d["scores"]>=lim)):
                            reason=("重复" if sim[:,j].max(initial=0)>=.5 else "同类定位偏差" if sim[:,j].max(initial=0)>=.2 else "其他类别达标" if iou[:,j].max(initial=0)>=.5 else "其他")
                            total[(key,"误报≥%.2f"%lim,reason)]+=1
                            errors.append(dict(图片=n,分组=part,方案=key,展示阈值=lim,类别=ZH[d['labels'][j]-1],
                               分数=d["scores"][j],误报类型=reason,同类最大IoU=sim[:,j].max(initial=0),
                               框号=j+1,xyxy=','.join(f'{v:.2f}' for v in d["boxes"][j])))
            for j,(a,b) in enumerate(zip(*pairs,strict=True)):
                transition=("保留" if a["hit"] else "新增") if b["hit"] else ("丢失" if a["hit"] else "均漏")
                row=dict(id=n,part=part,gt_index=j+1,label=ZH[gt["labels"][j]-1],
                  scale=("小" if sizes[j]<1024 else "中" if sizes[j]<96**2 else "大"),
                  gt=gt["boxes"][j].tolist(),threshold=thr,change=transition,old=a,new=b)
                out.append(row)
    for thr,retained,gained,lost in ((.5,622,11,0),(.75,407,56,16)):
        counts=Counter(r["change"] for r in out if r["threshold"]==thr)
        assert [counts[k] for k in ("保留","新增","丢失")]==[retained,gained,lost]
    return out,errors,total,classes

def seg_cases():
    ns=ids("validation")
    dev=set(ids("development"))
    with np.load(OUT/"cm.npz") as db:
        assert db["ids"].tolist()==ns
        a,b=db["base"],db["both"]
    records=[];cats=[]
    for i,n in enumerate(ns):
        for j,c in enumerate(ZH,1):
            size=int(a[i,j].sum())
            if not size:continue
            av,bv=[float(mask_scores(mat[i])[1][j]) for mat in (a,b)]
            row=dict(id=n,part="开发" if n in dev else "复核",label=c,channel=j,
                     pixels=size,old=av,new=bv,gain=bv-av,
                     missed_before=int(a[i,j,0]),missed_after=int(b[i,j,0]))
            records.append(row)
    for j,c in enumerate(["背景"]+ZH):
        for k,m in zip(["S+","R"],[a,b]):
            cm=m.sum(0)
            t=cm[j,j]
            denom=cm[j].sum()
            cats.append(dict(类别=c,方案=k,标注像素=denom,命中像素=t,漏判背景=cm[j,0] if j else 0,背景误判为前景类=cm[0,j] if j else 0,
                        IoU=float(mask_scores(cm)[1][j]),召回率=t/denom,精确率=t/cm[:,j].sum()))
    return records,cats
def export():
    protocol()
    results=read(OUT/"final.json")["scores"]
    fmt=lambda seq:','.join(f'{v:.3f}' for v in seq) if seq else ''
    data,err,total,classes=box_cases()
    rows=[]
    for r in data:
        row=dict(图片=r["id"],分组=r["part"],标注序号=r["gt_index"],类别=r["label"],尺寸=r["scale"],标注框=fmt(r["gt"]),
            IoU门槛=r["threshold"],变化=r["change"])
        for src,prefix in [("old","S+"),("new","R")]:
            u=r[src]
            for k,field in [("hit","命中"),("score","参考框分数"),("iou","参考框IoU"),("best","最高同类IoU"),("reason","状态")]:
                row[prefix+field]=u[k]
            row[prefix+"参考框"]=fmt(u["box"])
        rows.append(row)
    save_csv(OUT/"逐目标匹配.csv",rows)
    save_csv(OUT/"误报明细.csv",err)
    details=[dict(方案=m,范围=scope,因素=reason,数量=count) for (m,scope,reason),count in sorted(total.items())]
    save_csv(OUT/"检测错误统计.csv",details)
    print(details)
    by_cls=[dict(类别=c,原漏检=classes[("S+",c)],现漏检=classes[("R",c)]) for c in ZH]
    save_csv(OUT/"漏检分布.csv",by_cls)
    print([x for x in by_cls if x['现漏检']])
    for key in ["S+","R"]:
        for scope,m in [("误报≥0.25","fp25"),("误报≥0.50","fp50")]:
            assert sum(v for (k,s,q),v in total.items() if k==key and s==scope)==results[key]["validation"][m]
    seg,cats=seg_cases()
    save_csv(OUT/"分割混淆.csv",cats)
    save_csv(OUT/"分割逐图逐类.csv",[dict(图片=v["id"],分组=v["part"],类别=v["label"],标注像素=v["pixels"],
        原IoU=v["old"],新IoU=v["new"],变化百分点=100*v["gain"],原漏判背景=v["missed_before"],新漏判背景=v["missed_after"]) for v in seg])
    for k in [.5,.75]:
        for ch in ["新增","丢失"]:
            vals=[r for r in data if r['threshold']==k and r['change']==ch]
            print(k,ch,len(vals),[(t,sum(r["new" if ch=="新增" else "old"]["score"]>=t for r in vals)) for t in (0,.05,.1,.25,.5)])
    for key in ["S+","R"]:
        groups=load(key)
        gt=[annotation(n) for n in ids('validation')]
        items=[integer(d,g) for d,g in zip(groups,gt)]
        print(key,"float and integer x original and alternative one-to-one pairing")
        values=[]
        for box,ds in [("连续",groups),("整数",items)]:
            for matching in [False,True]:
                m=results[key]['validation']
                ap=float(ap_for_boxes(ds,gt,unmatched=matching).mean())
                values.append(dict(方案=key,坐标=box,匹配="尚未配对中最高IoU" if matching else "所有标注中最高IoU",AP50=ap,综合分=(m['macro_f1']+m['mIoU']+ap)/3))
        print(values)
        if key=="S+":all_scores=values.copy()
        else:all_scores+=values
    save_csv(OUT/"评分口径拆解.csv",all_scores)
if __name__=="__main__":export()

