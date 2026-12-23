"""Threshold-only calibration on fixed, image-level validation scores."""
import copy
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
BASE = .55
GRID = sorted(range(8,33), key=lambda x: (abs(x-22), x))
GRID = np.array(GRID, dtype=float) / 40
PENALTIES = (1., .6, .3, .1)
NAMES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
ZH = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()


def save_table(name, rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, data):
    (ROOT/name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2,
                                      default=lambda x:x.tolist()),encoding="utf-8")


def metrics(pred, labels):
    # Boolean predictions and raw +1/-1 labels; ignore 0 for each class separately.
    tp = (pred & (labels==1)).sum(axis=-2)
    fp = (pred & (labels==-1)).sum(axis=-2)
    fn = (~pred & (labels==1)).sum(axis=-2)
    return {"TP":tp,"FP":fp,"FN":fn,"Precision":tp/np.maximum(1,tp+fp),
            "Recall":tp/np.maximum(1,tp+fn),"F1":2*tp/np.maximum(1,2*tp+fp+fn)}


def split_folds(labels, count, seed):
    """Iterative stratification, assigning rarest remaining positives first."""
    rng=np.random.default_rng(seed)
    positive = labels==1
    folds=np.full(len(labels),-1,dtype=int)
    remaining=np.full(count,len(labels)//count,dtype=int)
    remaining[:len(labels)%count]+=1
    need=remaining[:,None]*positive.sum(0)[None,:]/len(labels)
    while (folds==-1).any():
        support=positive[folds==-1].sum(0)
        if not support.any():
            missing=rng.permutation(np.flatnonzero(folds==-1))
            folds[missing]=np.repeat(np.arange(count),remaining)
            break
        rare=int(rng.choice(np.flatnonzero(support==support[support>0].min())))
        candidates=rng.permutation(np.flatnonzero((folds==-1)&positive[:,rare]))
        for i in candidates:
            eligible=np.flatnonzero(remaining>0)
            deficits=need[eligible,rare]
            eligible=eligible[deficits>=deficits.max()-1.e-10]
            eligible=eligible[remaining[eligible]==remaining[eligible].max()]
            group=int(rng.choice(eligible))
            folds[i]=group
            remaining[group]-=1
            need[group]-=positive[i]
    # Refine multi-label balance without using scores. Swapping two IDs keeps
    # fold sizes fixed. Cost is half the change in sum of squared supports.
    y = positive.astype(np.int32)
    distance = y.sum(1)[:,None] + y.sum(1)[None,:] - 2*(y @ y.T)
    while True:
        counts = np.stack([y[folds==k].sum(0) for k in range(count)])
        if np.ptp(counts,axis=0).max() <= 1:
            break
        prod = counts[folds] @ y.T
        cost = distance + prod + prod.T - prod.diagonal()[:,None] - prod.diagonal()[None,:]
        a,b = np.unravel_index(cost.argmin(),cost.shape)
        if cost[a,b] >= 0:
            break
        folds[a],folds[b] = folds[b],folds[a]
    return folds


def fit(scores, labels, strength, min_support):
    predictions=scores[None,:,:]>=GRID[:,None,None]
    per_class=metrics(predictions, labels)["F1"]
    n=(labels==1).sum(0)
    loss=strength*np.abs(GRID[:,None]-BASE)/np.sqrt(np.maximum(n,1))
    # The grid is ordered nearest to .55, then lower value, to resolve ties.
    selected=GRID[np.argmax(per_class-loss,axis=0)].copy()
    selected[n<min_support]=BASE
    return selected


def robust(scores, labels):
    folds=split_folds(labels,5,42)
    cuts=[]
    oof=np.zeros_like(labels,dtype=bool)
    trace=[]
    inner_assignment=np.full((len(labels),5),-1,dtype=int)
    for k in range(5):
        fit_idx=np.flatnonzero(folds!=k)
        held=np.flatnonzero(folds==k)
        x,y=scores[fit_idx],labels[fit_idx]
        inner=split_folds(y,3,42+k+1)
        inner_assignment[fit_idx,k]=inner
        trials={}
        for strength in PENALTIES:
            cross=np.zeros_like(y,dtype=bool)
            for h in range(3):
                cut=fit(x[inner!=h],y[inner!=h],strength,4)
                cross[inner==h]=x[inner==h]>=cut
            trials[strength]=float(metrics(cross,y)["F1"].mean())
        chosen=max(trials,key=lambda v:(trials[v],v))
        cut=fit(x,y,chosen,4)
        cuts.append(cut)
        oof[held]=scores[held]>=cut
        trace.append({"外折":k+1,"校准数":len(fit_idx),"复核数":len(held),"选择λ":chosen,
                      **{f"内层折外F1_λ{v}":trials[v] for v in PENALTIES},
                      "外折A_F1":metrics(scores[held]>=BASE,labels[held])["F1"].mean(),
                      "外折B_F1":metrics(oof[held],labels[held])["F1"].mean()})
    median=np.median(cuts,axis=0)
    improved=metrics(oof,labels)["F1"]>metrics(scores>=BASE,labels)["F1"]
    return dict(thresholds=np.where(improved,median,BASE),oof=oof,folds=folds,
                inner=inner_assignment,median=median,improved=improved,cuts=np.stack(cuts),trace=trace)


def run():
    with np.load(ROOT/"validation_inputs.npz",allow_pickle=False) as data:
        ids, scores, truth = data["ids"], data["scores"], data["truth"]
    assert scores.shape==truth.shape==(315,20) and len(ids)==len(set(ids))==315
    assert ids.tolist()==(ROOT/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    assert np.isin(truth,[-1,0,1]).all() and np.isfinite(scores).all()
    original=json.loads((ROOT/"A.json").read_text(encoding="utf-8"))
    assert original["classification"]["thresholds"]==[BASE]*20 and original["spatial"][1]==0
    summary=robust(scores,truth)
    cuts={"A":np.full(20,BASE),"B":summary["thresholds"],"C":fit(scores,truth,0.,0)}
    for name in ("B","C"):
        plan=copy.deepcopy(original)
        plan["classification"]["thresholds"]=cuts[name].tolist()
        save_json(name+".json",plan)
    # Keep single-image inference synchronized with the just-fitted configurations.
    from checkpoint_id import SHA256
    save_json("selected.json",{"checkpoint_sha256":SHA256,"plans":{
        name:json.loads((ROOT/f"{name}.json").read_text(encoding="utf-8")) for name in cuts}})
    predictions={name:scores>=cut for name,cut in cuts.items()}
    predictions["B_OOF"]=summary["oof"]
    stats={key:metrics(pred,truth) for key,pred in predictions.items()}
    assert np.all(stats["C"]["F1"]>=stats["A"]["F1"])
    tables=[]
    for j,c in enumerate(NAMES):
        row={"类别":ZH[j],"VOC":c,"有效正例":int((truth[:,j]==1).sum()),"忽略":int((truth[:,j]==0).sum()),
             **{k+"_阈值":cuts[k][j] for k in cuts},
             **{f"折{k+1}":summary["cuts"][k,j] for k in range(5)},
             "中位数":summary["median"][j],"标准差":np.std(summary["cuts"][:,j]),
             "极差":np.ptp(summary["cuts"][:,j]),"折外提升":bool(summary["improved"][j])}
        for key,m in stats.items():
            row.update({f"{key}_{field}":arr[j] for field,arr in m.items()})
            row[f"{key}_F1变化_百分点"]=100*(m["F1"][j]-stats["A"]["F1"][j])
        tables.append(row)
    save_table("逐类阈值与指标.csv",tables)
    save_table("嵌套五折.csv",summary["trace"])
    save_table("各折样本.csv",[{"图像ID":image_id,"外折":summary["folds"][i]+1,
                              **{f"外层{k+1}内折":int(summary["inner"][i,k]+1) or "" for k in range(5)}}
                             for i,image_id in enumerate(ids)])
    changes=[]
    for i,c in np.argwhere((predictions["C"]!=predictions["A"])|(predictions["B"]!=predictions["A"])):
        changes.append({"图像ID":ids[i],"类别":ZH[c],"VOC":NAMES[c],"真值":int(truth[i,c]),"融合分数":float(scores[i,c]),
                        **{k+"_阈值":float(v[c]) for k,v in cuts.items()},
                        **{k+"_判定":1 if p[i,c] else -1 for k,p in predictions.items()},
                        **{k+"_相对A":("相同" if predictions[k][i,c]==predictions["A"][i,c] else
                                      "忽略" if truth[i,c]==0 else
                                      "改进" if predictions[k][i,c]==(truth[i,c]==1) else "退步") for k in ("B","C")}})
    if changes:
        save_table("全部判定变化.csv",changes)
    raw={k:{"macro_f1":float(m["F1"].mean()),**{q:int(m[q].sum()) for q in ("TP","FP","FN")}} for k,m in stats.items()}
    save_json("calibration.json",{"stats":raw,"cuts":cuts,"outer_cuts":summary["cuts"],
                                  "selected_lambdas":[row["选择λ"] for row in summary["trace"]],
                                  "valid_pairs":int((truth!=0).sum()),"oof":summary["oof"].astype(int)})
    print(raw)
    for r in tables:
        if r["C_阈值"]!=BASE or r["B_阈值"]!=BASE:
            print(r["VOC"],r["B_阈值"],r["C_阈值"],round(r["B_OOF_F1变化_百分点"],3),round(r["C_F1变化_百分点"],3))


if __name__=="__main__":
    run()
