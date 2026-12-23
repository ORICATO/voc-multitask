"""Aggregate evaluation after locking all 700 predictions. No model selection or fitting."""
from pathlib import Path
import sys,zipfile,runpy,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/"combo3_ep27_C512_700最终评分"
sys.path[:0]=[str(ROOT/"源码"),str(OLD)]
from settings import digest,read,write,plan
from measure import metrics,flat_info
from val_metrics import save_csv,average_f1,ap_for_boxes,confusion,mask_scores
from voc_kd_inputs.metrics import macro_f1,mean_iou
from score_c import labels,boxes,mask

def raw_results(path,names):
    with np.load(path,allow_pickle=False) as a:
        assert a["ids"].tolist()==names and len(names)==700
        assert sum(a['counts'])==len(a["boxes"]) and a["counts"].max()<=100
        k=("boxes","scores","labels")
        groups=np.cumsum(a["counts"])[:-1]
        return a["probs"],[dict(zip(k,r,strict=True)) for r in zip(*[np.split(a[key],groups) for key in k],strict=True)]

def score(data,truth,root):
    old=OLD/"C512"
    baseline=read(old/"scores.json")
    log=read(root/"manifest.json")
    assert log["checkpoint_sha256"]==digest(ROOT/"E27C-S.pth")==read(ROOT/"复核"/"完整权重核验.json")["checkpoint_sha256"]
    assert log["recipe"]=="E27C-S" and log["n_images"]==log["backbone_images"]==700
    assert digest(data/"split_test.txt")==log["ids_sha256"]==baseline["ids_sha256"]
    names=(data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    for f,meta in [(old,baseline),(root,log)]:
        assert digest(f/"predictions.zip")==meta["package_sha256"] and digest(f/"raw.npz")==meta["raw_sha256"]
    folder=root/"predictions"
    check=runpy.run_path(str(data/"check_predictions.py"))["check"]
    check.__globals__.update(PRED_DIR=str(folder/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert check()
    for task in ("detection","segmentation"):
        checker=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert checker(["--data-root",str(data),"--pred-dir",str(folder/task)])==0
    prob,ds=raw_results(root/"raw.npz",names)
    prob0,dc=raw_results(old/"raw.npz",names)
    np.testing.assert_array_equal(prob,prob0)
    with zipfile.ZipFile(root/"predictions.zip") as packet,zipfile.ZipFile(old/"predictions.zip") as ref:
        members=packet.namelist()
        assert len(set(members))==len(members)==1420 and packet.testzip() is None
        assert all(packet.read(n)==(root/n).read_bytes() for n in members)
        same={k:sum(packet.read(i)==ref.read(i) for i in members if i.startswith(f"predictions/{k}/"))
              for k in ("classification","segmentation")}
        assert same=={"classification":20,"segmentation":700}
        prediction=labels(packet,"predictions/classification/{}_predictions.txt",names)
        assert np.isin(prediction,[-1,1]).all() and np.array_equal(prediction==1,prob>=plan()["classification"]["thresholds"])
        xml=[boxes(packet.read(f"predictions/detection/{sid}.xml"),True) for sid in names]
        masks=[mask(packet.read(f"predictions/segmentation/{sid}.png")) for sid in names]
    print("Prediction export verified",same,flush=True)
    assert digest(truth)==baseline["truth_sha256"]
    with zipfile.ZipFile(truth) as src:
        y=labels(src,"Classification/{}.txt",names)
        assert y.shape==(700,20) and np.isin(y,[-1,0,1]).all()
        gt=[];targets=[]
        for sid,p in zip(names,masks,strict=True):
            g=boxes(src.read(f"Annotations/{sid}.xml"),False)
            g["shape"]=p.shape
            gt.append(g)
            targets.append(mask(src.read(f"SegmentationClass/{sid}.png")))
            assert p.shape==targets[-1].shape and p.max()<=20
    f=macro_f1(prediction==1,y)
    iou,_=mean_iou(masks,targets)
    matrix=sum(confusion(m,z) for m,z in zip(masks,targets,strict=True))
    np.testing.assert_allclose([f,iou],[average_f1(prediction==1,y).mean(),mask_scores(matrix)[0]],rtol=0,atol=1.e-10)
    export_ap=float(ap_for_boxes(xml,gt,unmatched=True).mean())
    results={};hit={}
    for code,d in [("S",ds),("C",dc)]:
        stats=metrics(d,gt,verify=True)
        stats.update(macro_f1=f,mIoU=iou,mean=(f+iou+stats["AP50"])/3,export_mean=(f+iou+stats["integer_AP50"])/3)
        if code=="C":
            for key,archived in [("AP50","mAP50"),("macro_f1","macro_f1"),("mIoU","mIoU"),("mean","mean"),("integer_AP50","export_AP50"),("export_mean","export_mean")]:
                assert abs(stats[key]-baseline[archived])<1e-10
        else:
            assert abs(stats["integer_AP50"]-export_ap)<1e-10
        assert stats["small"]==193 and stats["targets"]==1805
        results[code]=stats
        _,hit[code],size,_=flat_info(d,gt)
        print(code,stats,flush=True)
    small=size<32**2
    delta={}
    for k,m in [("small",small),("other",~small),("all",np.ones(len(size),bool))]:
        c=(hit["C"]>=0)&m;s=(hit["S"]>=0)&m
        delta[k]=dict(gained=int((~c&s).sum()),lost=int((c&~s).sum()),retained=int((c&s).sum()))
    print("Paired change",delta)
    write(HERE/"测试集成绩.json",dict(**log,truth_source=truth.name,truth_sha256=baseline["truth_sha256"],
            identical_export_files=same,format_checks="passed",n_files=1420,scores=results,comparison_C_to_S=delta))
    val=read(ROOT/"复核"/"完整权重核验.json")["scores"]
    rows=[]
    for group,info in [("验证集315",val),("测试集700",results)]:
        for code in ("C","S"):
            r=info[code]
            rows.append({"数据集":group,"模型":"E27C-S" if code=="S" else "E27-C",
                "分类 Macro-F1":r["macro_f1"],"检测 mAP50":r["AP50"],"检测 mAP75":r["AP75"],
                "分割 mIoU":r["mIoU"],"综合分":r["mean"],"整数框 mAP50":r["integer_AP50"],"整数框综合分":r["export_mean"],
                "目标总数":r["targets"],"IoU50命中":r["hit50"],"小目标总数":r["small"],"小目标命中":r["sHit50"],
                "小目标召回率":r["sRecall"],"小目标IoU75命中":r["sHit75"],
                "小目标命中_分数至少0.50":r["small_tp50"],"全部命中_分数至少0.50":r["tp50"],"全部误报_分数至少0.50":r["fp50"]})
    save_csv(HERE/"验证与测试成绩对照.csv",rows)
    save_csv(HERE/"检测展示阈值对照.csv",[{"方案":code,"检测框分数下限":q/100,"全部命中":r[f"tp{q:02d}"],
        "全部误报":r[f"fp{q:02d}"],"小目标命中":r[f"small_tp{q:02d}"],"小目标召回率":r[f"small_tp{q:02d}"]/r["small"]}
        for q in (5,10,25,50) for code,r in results.items()])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--predictions",type=Path,default=HERE/"S")
    a=p.parse_args()
    score(a.data,a.labels,a.predictions)
