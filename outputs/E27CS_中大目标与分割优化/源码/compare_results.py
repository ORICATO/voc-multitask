"""Descriptive image-paired validation analysis. No weights or policy changes."""
import numpy as np
from settings import ROOT,ids,read,write,area512,annotation,NAMES,ZH
from val_metrics import match_one_image,ap_for_boxes,mask_scores,save_csv,overlaps
from protocol import dsummary
OUT=ROOT/"评估"
def load(key):
    with np.load(OUT/(key+".npz"),allow_pickle=False) as db:
        assert db["ids"].tolist()==ids("validation")
        splits=np.cumsum(db["counts"])[:-1]
        keys=["boxes","labels","scores"]
        return [dict(zip(keys,row,strict=True)) for row in zip(*[np.split(db[k],splits) for k in keys],strict=True)]

def boot_ap(pred,gt,weights,thr):
    lengths=np.array([len(d["boxes"]) for d in pred])
    img=np.repeat(np.arange(len(gt)),lengths)
    conf=np.concatenate([d["scores"] for d in pred])
    label=np.concatenate([d['labels'] for d in pred])
    links=[match_one_image(d,g,threshold=thr) for d,g in zip(pred,gt)]
    hit=np.concatenate(links)>=0
    count=np.stack([np.bincount(g["labels"],minlength=21)[1:] for g in gt])
    m=np.zeros(len(weights),float)
    for k in range(20):
        idx=np.flatnonzero(label==k+1)
        ix=idx[np.argsort(-conf[idx],kind="stable")]
        tp=hit[ix]
        if not tp.any():continue
        ix=ix[:np.where(tp)[0][-1]+1]
        per=weights@count[:,k]
        for j in range(0,len(weights),100):
            w=weights[j:j+100,img[ix]]
            total=w.cumsum(1)[:,hit[ix]]
            good=w[:,hit[ix]]
            pre=good.cumsum(1)/np.maximum(1,total)
            m[j:j+100]+=(np.maximum.accumulate(pre[:,::-1],axis=1)[:,::-1]*good).sum(1)/np.maximum(1,per[j:j+100])/20
    ix=np.repeat(np.arange(len(gt)),weights[1])
    direct=ap_for_boxes([pred[i] for i in ix],[gt[i] for i in ix],threshold=thr).mean()
    assert abs(direct-m[1])<1e-10
    return m

def run():
    data=read(OUT/"final.json")["scores"]
    names=ids("validation")
    truth=[annotation(i) for i in names]
    models={k:load(k) for k in ("S","S+","Loc","Balance","Lite")}
    rng=np.random.default_rng(42)
    boot=[];gains=[];table=[]
    with np.load(OUT/"cm.npz") as f:
        assert f["ids"].tolist()==names
        matrix={"S":f["S"],"S+":f["fusion"],"Loc":f["fusion"]}
    for group in ("validation","review"):
        subset=set(ids(group))
        keep=[i for i,n in enumerate(names) if n in subset]
        gt=[truth[i] for i in keep];n=len(gt)
        weights=np.vstack([np.ones((1,n),dtype=int),rng.multinomial(n,np.full(n,1/n),size=5000)])
        series={}
        for m in ("S","S+","Loc"):
            d=[models[m][i] for i in keep]
            a,b=[boot_ap(d,gt,weights,t) for t in (.5,.75)]
            cm=matrix[m][keep]
            tp=cm.diagonal(axis1=1,axis2=2)
            union=cm.sum(1)+cm.sum(2)-tp
            pixels=weights@union
            seg=((weights@tp)/np.maximum(1,pixels)).sum(1)/np.maximum(1,(pixels>0).sum(1))
            series[m]={"AP50":a,"AP75":b,"mIoU":seg,"mean":(a+seg+data[m][group]["macro_f1"])/3}
            for key,vals in series[m].items():
                assert abs(vals[0]-data[m][group][key])<1e-10
                if m=="S":continue
                diff=(vals-series["S"][key])*100
                lo,hi=np.percentile(diff[1:],[2.5,97.5])
                boot.append(dict(split=group,recipe=m,metric=key,delta_pp=diff[0],lo_pp=lo,hi_pp=hi,draws=5000,seed=42))
                print(group,m,key,round(diff[0],4),np.round([lo,hi],4))
    save_csv(OUT/"配对重采样.csv",boot)
    y=np.concatenate([area512(g["boxes"],g["shape"]) for g in truth])
    for thr in (.50,.75):
        hits={}
        for m,det in models.items():
            arrays=[]
            for p,g in zip(det,truth):
                links=match_one_image(p,g,thr)
                positive=links>=0
                scores=np.full(len(g["labels"]),-1.)
                scores[links[positive]]=p["scores"][positive]
                arrays.append(scores)
            hits[m]=np.concatenate(arrays)
        for label,idx in [("全部",y>0),("小",y<1024),("中",(y>=1024)&(y<96**2)),("大",y>=96**2)]:
            for m in ("S+","Loc","Balance","Lite"):
                a=hits['S'][idx]>=0;b=hits[m][idx]>=0
                gains.append(dict(方案=m,IoU=thr,尺寸=label,总目标=len(a),原命中=int(a.sum()),新命中=int(b.sum()),
                               保留=int((a&b).sum()),新增=int((~a&b).sum()),丢失=int((a&~b).sum())))
        if thr==.50:
            assert np.array_equal(hits["S"][y<1024],hits["S+"][y<1024])
    save_csv(OUT/"按尺寸匹配变化.csv",gains)
    for split,name in [("validation","完整验证"),("review","锁定后复核"),("development","开发")]:
        for m,value in data.items():
            r=value[split]
            table.append({"分组":name,"方案":m,"图片数":r["n_images"],"分类Macro-F1":r["macro_f1"],
               "浮点mAP50":r["AP50"],"浮点mAP75":r["AP75"],"分割mIoU":r["mIoU"],"综合分":r["mean"],
               "比基线提高_百分点":100*(r["mean"]-data["S"][split]["mean"]),
               "整数框mAP50":r["integer_AP50"],"整数框综合分":r["integer_mean"],"小目标命中":r["sHit50"],
               "中目标命中":r["med50"],"大目标命中":r["large50"],"全部命中IoU75":r["hit75"],"展示0.50命中":r["tp50"],"展示0.50误报":r["fp50"]})
    save_csv(ROOT/"验证成绩对照.csv",table)
if __name__=="__main__":run()

