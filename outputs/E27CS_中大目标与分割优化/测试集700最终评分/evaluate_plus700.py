"""Aggregate evaluation of the immutable E27C-S+ export with an archived E27C-S comparison."""
from pathlib import Path
import sys,zipfile,runpy,argparse,io,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/"E27C_小目标检测改进"/"测试集700最终评分"
sys.path.insert(0,str(ROOT/"源码"))
from settings import digest,read,write,plan,area512,NAMES,ZH
from measure import flat_info
from protocol import dsummary
from val_metrics import save_csv,average_f1,ap_for_boxes,confusion,mask_scores
from voc_kd_inputs.metrics import macro_f1,mean_iou
from check_validation_export import unpack

def classes(packet,path,names):
    values=[]
    for category in NAMES:
        records=[line.split() for line in packet.read(path.format(category)).decode("utf-8-sig").splitlines() if line.strip()]
        assert [x for x,v in records]==names
        values.append([int(v) for x,v in records])
    return np.array(values).T

def mask(packet,path):
    with Image.open(io.BytesIO(packet.read(path))) as im:
        return np.array(im,dtype=np.uint8)

def raw_results(path,names):
    with np.load(path,allow_pickle=False) as a:
        assert a["ids"].tolist()==names and len(names)==700
        assert sum(a['counts'])==len(a["boxes"]) and a["counts"].max()<=100
        k=("boxes","scores","labels")
        groups=np.cumsum(a["counts"])[:-1]
        return a["probs"],[dict(zip(k,r,strict=True)) for r in zip(*[np.split(a[key],groups) for key in k],strict=True)]

def score(data,truth,root):
    val=read(ROOT/"评估"/"final.json")
    baseline=read(OLD/"测试集成绩.json")
    log=read(root/"manifest.json")
    assert log["checkpoint_sha256"]==digest(ROOT/"E27C-Splus.pth")==val["checkpoint"]
    assert log["config_sha256"]==val["selection"]
    assert log["recipe"]=="S+" and log["n_images"]==log["backbone_images"]==700
    assert digest(data/"split_test.txt")==log["ids_sha256"]==baseline["ids_sha256"]
    names=(data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    for f,meta in [(OLD/"S",baseline),(root,log)]:
        assert digest(f/"predictions.zip")==meta["package_sha256"] and digest(f/"raw.npz")==meta["raw_sha256"]
    folder=root/"predictions"
    check=runpy.run_path(str(data/"check_predictions.py"))["check"]
    check.__globals__.update(PRED_DIR=str(folder/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert check()
    for task in ("detection","segmentation"):
        checker=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert checker(["--data-root",str(data),"--pred-dir",str(folder/task)])==0
    prob,dp=raw_results(root/"raw.npz",names)
    prob0,ds=raw_results(OLD/"S"/"raw.npz",names)
    np.testing.assert_array_equal(prob,prob0)
    with zipfile.ZipFile(root/"predictions.zip") as packet,zipfile.ZipFile(OLD/"S"/"predictions.zip") as ref:
        members=packet.namelist()
        assert len(set(members))==len(members)==1420 and packet.testzip() is None
        assert all(packet.read(n)==(root/n).read_bytes() for n in members)
        same={k:sum(packet.read(i)==ref.read(i) for i in members if i.startswith(f"predictions/{k}/"))
              for k in ("classification","segmentation","detection")}
        assert same["classification"]==20
        prediction=classes(packet,"predictions/classification/{}_predictions.txt",names)
        assert np.isin(prediction,[-1,1]).all() and np.array_equal(prediction==1,prob>=plan()["classification"]["thresholds"])
        xml=[unpack(packet.read(f"predictions/detection/{sid}.xml")) for sid in names]
        masks=[mask(packet,f"predictions/segmentation/{sid}.png") for sid in names]
        old_masks=[mask(ref,f"predictions/segmentation/{sid}.png") for sid in names]
    def keys(d):
        return [(int(l),float(s),tuple(b)) for b,l,s in zip(d["boxes"],d["labels"],d["scores"],strict=True)]
    small_boxes=0
    for p,s,img in zip(dp,ds,masks,strict=True):
        assert len(p["scores"])==len(s["scores"])
        protect=area512(s["boxes"],img.shape)<64**2
        old=Counter(k for k,ok in zip(keys(s),protect) if ok)
        assert not old-Counter(keys(p))
        small_boxes+=int(protect.sum())
    print("Predictions verified",same,small_boxes,flush=True)
    assert digest(truth)==baseline["truth_sha256"]
    with zipfile.ZipFile(truth) as src:
        y=classes(src,"Classification/{}.txt",names)
        assert y.shape==(700,20) and np.isin(y,[-1,0,1]).all()
        gt=[];targets=[]
        for sid,p in zip(names,masks,strict=True):
            tree=ET.fromstring(src.read(f"Annotations/{sid}.xml"))
            b=[];cats=[]
            for obj in tree.findall("object"):
                x1,y1,x2,y2=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
                b.append((x1-1,y1-1,x2,y2));cats.append(NAMES.index(obj.findtext("name"))+1)
            gt.append(dict(boxes=np.array(b,dtype=float).reshape(-1,4),labels=np.array(cats,dtype=int),shape=p.shape))
            targets.append(mask(src,f"SegmentationClass/{sid}.png"))
            assert p.shape==targets[-1].shape and p.max()<=20
    f=macro_f1(prediction==1,y)
    fcls=average_f1(prediction==1,y)
    np.testing.assert_allclose(f,fcls.mean(),rtol=0,atol=1.e-10)
    export_ap=float(ap_for_boxes(xml,gt,unmatched=True).mean())
    results={};hit={};detail=[]
    for code,d,m in [("S+",dp,masks),("S",ds,old_masks)]:
        iou,per_iou=mean_iou(m,targets)
        matrix=sum(confusion(p,z) for p,z in zip(m,targets,strict=True))
        np.testing.assert_allclose(iou,mask_scores(matrix)[0],rtol=0,atol=1.e-10)
        stats=dsummary(d,gt,verify=True)
        stats.update(macro_f1=f,mIoU=iou,mean=(f+iou+stats["AP50"])/3,integer_mean=(f+iou+stats["integer_AP50"])/3)
        if code=="S":
            for k,v in baseline["scores"]["S"].items():
                assert abs(stats["integer_mean" if k=="export_mean" else k]-v)<1e-10,(k,v)
        else:
            assert abs(stats["integer_AP50"]-export_ap)<1e-10
        assert stats["small"]==193 and stats["targets"]==1805
        results[code]=stats
        for threshold in (.5,.75):
            _,hit[code,threshold],size,_=flat_info(d,gt,threshold)
        ap=ap_for_boxes(d,gt);strict=ap_for_boxes(d,gt,threshold=.75)
        for j,c in enumerate(ZH):
            detail.append({"方案":code,"类别":c,"分类F1":fcls[j],"AP50":ap[j],"AP75":strict[j],"分割IoU":per_iou[j+1]})
        detail.append({"方案":code,"类别":"背景","分割IoU":per_iou[0]})
        print(code,stats,flush=True)
    paired=[]
    for threshold in (.5,.75):
        for k,m in [("全部",np.ones(len(size),bool)),("小",size<32**2),("中",(size>=32**2)&(size<96**2)),("大",size>=96**2)]:
            c=(hit["S",threshold]>=0)&m;s=(hit["S+",threshold]>=0)&m
            paired.append(dict(IoU=threshold,尺寸=k,真值数=int(m.sum()),原命中=int(c.sum()),新命中=int(s.sum()),
                          新增=int((~c&s).sum()),丢失=int((c&~s).sum()),保留=int((c&s).sum())))
    print("Paired changes",paired)
    write(HERE/"测试集成绩.json",dict(**log,truth_source=truth.name,truth_sha256=baseline["truth_sha256"],
            identical_export_files=same,protected_boxes=small_boxes,format_checks="passed",n_files=1420,scores=results,paired=paired))
    rows=[]
    for group,info in [("验证集315",{k:val["scores"][k]["validation"] for k in results}),("测试集700",results)]:
        for code in ("S","S+"):
            r=info[code]
            rows.append({"数据集":group,"模型":"E27C-"+code,"分类 Macro-F1":r["macro_f1"],"检测 mAP50":r["AP50"],
                "检测 mAP75":r["AP75"],"分割 mIoU":r["mIoU"],"综合分":r["mean"],"整数框 mAP50":r["integer_AP50"],
                "整数框综合分":r["integer_mean"],"目标总数":r["targets"],"IoU50命中":r["hit50"],"IoU75命中":r["hit75"],
                "小目标总数":r["small"],"小目标命中":r["sHit50"],"小目标召回率":r["sRecall"],
                "全部命中_分数至少0.50":r["tp50"],"全部误报_分数至少0.50":r["fp50"]})
    save_csv(HERE/"验证与测试成绩对照.csv",rows)
    save_csv(HERE/"按尺寸匹配变化.csv",paired);save_csv(HERE/"测试集逐类成绩.csv",detail)
    save_csv(HERE/"检测展示阈值对照.csv",[{"方案":code,"检测框分数下限":q/100,"全部命中":r[f"tp{q:02d}"],
        "全部误报":r[f"fp{q:02d}"],"小目标命中":r[f"small_tp{q:02d}"],"小目标召回率":r[f"small_tp{q:02d}"]/r["small"]}
        for q in (5,10,25,50) for code,r in results.items()])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--predictions",type=Path,default=HERE/"Splus")
    a=p.parse_args()
    score(a.data,a.labels,a.predictions)
