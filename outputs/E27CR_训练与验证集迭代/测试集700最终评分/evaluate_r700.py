"""Score one frozen E27C-R export. Produce aggregate validation and test comparisons."""
from pathlib import Path
import sys,zipfile,runpy,argparse,io,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"源码"))
from settings import digest,read,write,plan,NAMES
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
    truth_hash="282e6431d745e274814ffe778b8ea465b4cf7e9ebba27d482946c30426aa3285"
    log=read(root/"manifest.json")
    assert log["checkpoint_sha256"]==digest(ROOT/"E27C-R.pth")==val["checkpoint"]
    assert log["config_sha256"]==val["selection"]==digest(ROOT/"增量"/"selection.json")
    assert log["recipe"]=="R" and log["n_images"]==log["backbone_images"]==700
    assert digest(data/"split_test.txt")==log["ids_sha256"]
    names=(data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    assert digest(root/"predictions.zip")==log["package_sha256"] and digest(root/"raw.npz")==log["raw_sha256"]
    valxml=read(ROOT/"评估"/"XML复验.json")
    assert valxml["weights_sha256"]==log["checkpoint_sha256"] and valxml["recipe"]=="R"
    assert valxml["package_sha256"]==digest(ROOT/"评估"/"验证集315预测.zip")
    assert valxml["integer_mean"]==val["scores"]["R"]["validation"]["integer_mean"]
    folder=root/"predictions"
    check=runpy.run_path(str(data/"check_predictions.py"))["check"]
    check.__globals__.update(PRED_DIR=str(folder/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert check()
    for task in ("detection","segmentation"):
        checker=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert checker(["--data-root",str(data),"--pred-dir",str(folder/task)])==0
    prob,dp=raw_results(root/"raw.npz",names)
    with zipfile.ZipFile(root/"predictions.zip") as packet:
        members=packet.namelist()
        assert len(set(members))==len(members)==1420 and packet.testzip() is None
        assert all(packet.read(n)==(root/n).read_bytes() for n in members)
        prediction=classes(packet,"predictions/classification/{}_predictions.txt",names)
        assert np.isin(prediction,[-1,1]).all() and np.array_equal(prediction==1,prob>=plan()["classification"]["thresholds"])
        xml=[unpack(packet.read(f"predictions/detection/{sid}.xml")) for sid in names]
        masks=[mask(packet,f"predictions/segmentation/{sid}.png") for sid in names]
    print("R raw and course exports verified before reading labels",flush=True)
    assert digest(truth)==truth_hash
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
    iou,per_iou=mean_iou(masks,targets)
    matrix=sum(confusion(p,z) for p,z in zip(masks,targets,strict=True))
    np.testing.assert_allclose(iou,mask_scores(matrix)[0],rtol=0,atol=1.e-10)
    stats=dsummary(dp,gt,verify=True)
    stats.update(macro_f1=f,mIoU=iou,mean=(f+iou+stats["AP50"])/3,integer_mean=(f+iou+stats["integer_AP50"])/3)
    assert abs(stats["integer_AP50"]-export_ap)<1e-10
    assert stats['n_images']==len(names)
    score_val=val["scores"]["R"]["validation"]
    diffs={k:100*(stats[k]-score_val[k]) for k in ("macro_f1","AP50","AP75","mIoU","mean","integer_AP50","integer_mean")}
    write(HERE/"测试集成绩.json",dict(**log,truth_source=truth.name,truth_sha256=truth_hash,
            format_checks="passed",n_files=1420,scores={"R":stats},validation=score_val,delta_pp=diffs))
    rows=[]
    for group,r in [("验证集315",score_val),("测试集700",stats)]:
        rows.append({"数据集":group,"模型":"E27C-R","分类 Macro-F1":r["macro_f1"],"检测 mAP50":r["AP50"],
            "检测 mAP75":r["AP75"],"分割 mIoU":r["mIoU"],"综合分":r["mean"],"整数框 mAP50":r["integer_AP50"],
            "整数框综合分":r["integer_mean"],"目标总数":r["targets"],"IoU50命中":r["hit50"],"IoU75命中":r["hit75"]})
    save_csv(HERE/"验证与测试成绩对照.csv",rows)
    compare=[]
    for name,k in [("分类 Macro-F1","macro_f1"),("检测 mAP50","AP50"),("检测 mAP75（诊断指标）","AP75"),("分割 mIoU","mIoU"),("综合分","mean"),("整数框 mAP50","integer_AP50"),("整数框综合分","integer_mean")]:
        compare.append({"指标":name,"验证集315_百分制":100*score_val[k],"测试集700_百分制":100*stats[k],"测试减验证_百分点":diffs[k]})
        print(name,*[round(x,6) for x in list(compare[-1].values())[1:]])
    save_csv(HERE/"分数与差值.csv",compare)
    print("targets, hits 50 and 75",stats["targets"],stats["hit50"],stats["hit75"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--predictions",type=Path,default=HERE/"R")
    a=p.parse_args()
    score(a.data,a.labels,a.predictions)
