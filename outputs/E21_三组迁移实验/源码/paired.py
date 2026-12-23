"""Descriptive paired validation analysis, with no parameter changes or model ranking by review results."""
from pathlib import Path
import numpy as np
from settings import ROOT,read,write,ids,annotation,area512,digest
from protocol import foreground
from val_metrics import save_csv,match_one_image,ap_for_boxes,average_f1,mask_scores
OUT=ROOT/"评估"
PAIRS=[("A","J"),("A","A_shared"),("B","A"),("B","J"),("C0","A"),("C0","C0_shared"),("C","C0"),("C","J"),("C","A"),("C","B"),("F","B"),("C","F"),("C","V_R"),("B","V_R"),("V_R","V_A"),("V_J","J"),("V_R","V_J")]
def load(k):
    with np.load(OUT/(k+".npz"),allow_pickle=False) as g:
        assert g["ids"].tolist()==ids("validation")
        splits=np.cumsum(g["counts"])[:-1];fields=["scores","labels","boxes"]
        ds=[dict(zip(fields,t)) for t in zip(*[np.split(g[n],splits) for n in fields],strict=True)]
        return dict(cl=g["classification"],mat=g["cm"],det=ds)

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


def evaluate(k,rep,group,idx,w,data,y,gt):
    part=data[k]
    det=[part['det'][i] for i in idx]
    a,b=[boot_ap(det,gt,w,t) for t in (.5,.75)]
    cl=part['cl'][idx]
    pos=y==1;active=cl&(y!=0)
    tp=w@(active&pos).astype(np.int64)
    denom=w@(pos.astype(np.int64)+active)
    f=(2*tp/np.maximum(denom,1)).mean(1)
    cm=part['mat'][idx]
    diag=cm.diagonal(axis1=1,axis2=2)
    union=w@(cm.sum(1)+cm.sum(2)-diag)
    seg=((w@diag)/np.maximum(1,union)).sum(1)/np.maximum(1,(union>0).sum(1))
    result=dict(macro_f1=f,AP50=a,AP75=b,mIoU=seg,mean=(a+f+seg)/3)
    for key,v in result.items():
        assert abs(v[0]-rep[k][group][key])<1e-10,(k,key,v[0],rep[k][group][key])
    assert abs(f[1]-average_f1(np.repeat(cl,w[1],0),np.repeat(y,w[1],0)).mean())<1.e-10
    assert abs(seg[1]-mask_scores((cm*w[1,:,None,None]).sum(0))[0])<1.e-10
    return result

def match_pred(det,gt,t):
    ok=[]
    for a,b in zip(det,gt,strict=True):
        pairs=match_one_image(a,b,t)
        ok.append(np.isin(np.arange(len(b["labels"])),pairs))
    return np.concatenate(ok)

def run():
    from settings import check_splits
    check_splits()
    rep=read(OUT/"scores.json")["scores"]
    names=ids("validation");truth=[annotation(x) for x in names]
    classes=foreground(names)
    data={k:load(k) for k in sorted(set(k for q in PAIRS for k in q))}
    rng=np.random.default_rng(42)
    boot=[];points=[];classchanges=[];rows=[]
    for group in ("validation","review","development"):
        part=set(ids(group));idx=[i for i,n in enumerate(names) if n in part]
        n=len(idx);gt=[truth[i] for i in idx];labels=classes[idx]
        y=np.concatenate([area512(g["boxes"],g["shape"]) for g in gt])
        for k,r in rep.items():
            v=r[group]
            rows.append(dict(范围=group,组=k,图片=n,分类F1=100*v["macro_f1"],检测mAP50=100*v["AP50"],
                严格mAP75=100*v["AP75"],分割mIoU=100*v["mIoU"],综合分=100*v["mean"],相对E21联合=100*(v["mean"]-rep["J"][group]["mean"]),
                整数框换算综合=100*v["integer_mean"],小目标命中=v["sHit50"],小目标总数=v["small"],中目标命中=v["med50"],大目标命中=v["large50"],
                总命中50=v["hit50"],总命中75=v["hit75"],展示05命中=v["tp50"],展示05误报=v["fp50"]))
        if group!="development":
            w=np.vstack([np.ones((1,n),dtype=int),rng.multinomial(n,np.full(n,1/n),size=5000)])
            res={k:evaluate(k,rep,group,idx,w,data,labels,gt) for k in data}
            for first,other in PAIRS:
                for field,v in res[first].items():
                    d=100*(v-res[other][field])
                    lo,hi=np.percentile(d[1:],[2.5,97.5])
                    boot.append(dict(split=group,model=first,reference=other,metric=field,delta=d[0],lo95=lo,hi95=hi,draws=5000,seed=42))
                    if field=="mean":print(group,first,other,*[round(x,4) for x in (d[0],lo,hi)],flush=True)
        for t in (.5,.75):
            matches={k:match_pred([d['det'][i] for i in idx],gt,t) for k,d in data.items()}
            for first,other in PAIRS:
                for scale,mask in [('全部',y>0),('小',y<1024),('中',(y>=1024)&(y<96**2)),('大',y>=96**2)]:
                    a=matches[other][mask];b=matches[first][mask]
                    points.append(dict(split=group,model=first,reference=other,IoU=t,scale=scale,n=len(a),before=int(a.sum()),after=int(b.sum()),
                        retained=int((a&b).sum()),gained=int((~a&b).sum()),lost=int((a&~b).sum())))
        for first,other in PAIRS:
            positive=labels==1;ok=labels!=0
            a=(data[other]['cl'][idx]==positive)&ok
            b=(data[first]['cl'][idx]==positive)&ok
            classchanges.append(dict(split=group,model=first,reference=other,valid=int(ok.sum()),gained=int((~a&b).sum()),lost=int((a&~b).sum())))
    save_csv(OUT/'配对重采样.csv',boot)
    save_csv(OUT/'分类变化.csv',classchanges)
    save_csv(OUT/'框匹配变化.csv',points)
    save_csv(ROOT/'三组实验成绩.csv',rows)
if __name__=="__main__":run()
