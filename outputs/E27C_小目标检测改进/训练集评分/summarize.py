"""Cross-check saved predictions and build training-versus-validation tables."""
from pathlib import Path
import sys
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"源码"))
from settings import ROOT,DATA,ids,NAMES,ZH,annotation,area512,read,write,digest
from val_metrics import ap_for_boxes,match_one_image,mask_scores,save_csv,average_f1

def csv_rows(file):
    with file.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))

def boxes(file,names):
    with np.load(file,allow_pickle=False) as data:
        assert data["ids"].tolist()==names and sum(data["counts"])==len(data["labels"])
        split=np.cumsum(data["counts"])[:-1]
        keys=["boxes","labels","scores"]
        return [dict(zip(keys,row,strict=True)) for row in zip(*[np.split(data[k],split) for k in keys],strict=True)]

def classification(names):
    columns=[]
    for category in NAMES:
        with (DATA/"trainval"/"trainval_classification"/(category+"_trainval.txt")).open(encoding="utf-8-sig") as src:
            labels=dict(line.split() for line in src if line.strip())
        columns.append([int(labels[i]) for i in names])
    return np.array(columns).T

def matched(det,g,t):
    m=match_one_image(det,g,threshold=t)
    found=np.full(len(g["labels"]),-1.)
    found[m[m>=0]]=det["scores"][m>=0]
    return found

def run():
    training=read(HERE/"训练集成绩.json")
    validation=read(ROOT/"复核"/"完整权重核验.json")
    assert training["checkpoint_sha256"]==validation["checkpoint_sha256"]==digest(ROOT/"E27C-S.pth")
    assert training["train_ids_sha256"]==digest(ROOT/"train_ids.txt")
    values={"训练集":training["scores"],"验证集":validation["scores"]}
    summary=[];details=[];changes=[];breakdown=[]
    for split,label,folder,count in [("train","训练集",HERE,1258),("validation","验证集",ROOT/"复核",315)]:
        names=ids(split)
        gt=[annotation(n) for n in names]
        cats=np.concatenate([g["labels"] for g in gt])
        small=np.concatenate([area512(g["boxes"],g["shape"])<32**2 for g in gt])
        files=np.repeat(names,[len(g["boxes"]) for g in gt])
        found={}
        if split=="train":
            with np.load(HERE/"classification_segmentation.npz") as data:
                assert data["ids"].tolist()==names
                f1=average_f1(data["classes"],classification(names))
                mean,ious=mask_scores(data["matrices"].sum(0))
                assert abs(ious.mean()-mean)<1e-12
            assert len(csv_rows(HERE/"逐图核验.csv"))==1258
        for key in ["S","C"]:
            stat=values[label][key]
            pred=boxes(folder/f"{key}_{count}.npz",names)
            ap=ap_for_boxes(pred,gt);ap75=ap_for_boxes(pred,gt,threshold=.75)
            np.testing.assert_allclose([ap.mean(),ap75.mean()],[stat['AP50'],stat['AP75']],atol=1.e-10,rtol=0.)
            if split=="train":
                np.testing.assert_allclose([f1.mean(),mean],[stat['macro_f1'],stat["mIoU"]],atol=1.e-10,rtol=0.)
            assert abs(stat["mean"]-(stat["AP50"]+stat["macro_f1"]+stat["mIoU"])/3)<1e-10
            assert abs(stat["export_mean"]-(stat["integer_AP50"]+stat["macro_f1"]+stat["mIoU"])/3)<1e-10
            hits=np.concatenate([matched(d,g,.5) for d,g in zip(pred,gt,strict=True)])
            precise=np.concatenate([matched(d,g,.75) for d,g in zip(pred,gt,strict=True)])
            found[key]=hits
            assert (hits>=0).sum()==stat["hit50"] and small.sum()==stat["small"]
            assert (hits[small]>=0).sum()==stat["sHit50"] and (precise[small]>=0).sum()==stat["sHit75"]
            assert (hits[small]>=.5).sum()==stat["small_tp50"]
            summary.append({"划分":label,"图片数":count,"方案":"E27C-S" if key=='S' else 'E27-C',
                "分类 Macro-F1":stat["macro_f1"],"检测 mAP50":stat["AP50"],"检测 mAP75":stat["AP75"],
                "分割 mIoU":stat["mIoU"],"综合分":stat["mean"],"导出整数框 mAP50":stat["integer_AP50"],
                "导出整数框综合分":stat["export_mean"],"全部目标":len(cats),"命中@50":stat["hit50"],
                "含小目标图片":len(set(files[small])),"小目标总数":stat["small"],"小目标命中@50":stat["sHit50"],
                "小目标召回率@50":stat["sRecall"],"小目标命中@75":stat["sHit75"],
                "小目标命中@50且框分≥0.50":stat["small_tp50"],"全图误报@50且框分≥0.50":stat["fp50"]})
            if split=="train" and key=="S":
                for j,(en,cn) in enumerate(zip(NAMES,ZH),start=1):
                    mask=cats==j
                    details.append({"类别":cn,"VOC":en,"分类F1":f1[j-1],"AP50":ap[j-1],"AP75":ap75[j-1],
                        "分割IoU":ious[j],"真实目标":mask.sum(),"命中@50":(hits[mask]>=0).sum(),
                        "小目标数":(mask&small).sum(),"小目标命中@50":(hits[mask&small]>=0).sum(),
                        "小目标命中@75":(precise[mask&small]>=0).sum()})
                details.append({"类别":"背景","VOC":"background","分割IoU":ious[0]})
        c,s=found["C"],found["S"]
        for limit in [0,.10,.25,.50]:
            for sel,group in [(small,"小目标"),(~small,"其他尺寸"),(np.ones(len(small),bool),"全部")]:
                changes.append({"划分":label,"分数下限":limit,"分组":group,"真值数":int(sel.sum()),
                    "原C命中":int(((c>=limit)&sel).sum()),"S命中":int(((s>=limit)&sel).sum()),
                    "新增":int(((c<limit)&(s>=limit)&sel).sum()),"丢失":int(((s<limit)&(c>=limit)&sel).sum())})
        print(label,summary[-2],summary[-1],flush=True)
    save_csv(HERE/"训练与验证成绩对照.csv",summary)
    save_csv(HERE/"训练集逐类成绩.csv",details)
    save_csv(HERE/"检测命中变化.csv",changes)
    for k in ("macro_f1","AP50","AP75","mIoU","mean","integer_AP50","export_mean","sRecall"):
        t=training["scores"]["S"][k];v=validation["scores"]["S"][k]
        print(k,round(t,8),round(v,8),round((t-v)*100,4))
    print("C to S", [r for r in changes if r["分数下限"]==0 and r["划分"]=='训练集'])
if __name__=="__main__":run()
