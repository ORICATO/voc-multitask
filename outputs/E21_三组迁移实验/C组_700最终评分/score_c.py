"""Read the locked C predictions and two archived runs using a common local evaluator."""
import os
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
from verify_exports import parse as unpack
from checkpoint_id import SHA256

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


def score():
    data=Path(os.environ["VOC_DATA"])
    truth=data.parent/"VOC700训练集.zip"
    root=HERE/"C"
    log=read(root/"manifest.json")
    check=read(ROOT/"评估"/"checks.json")
    assert digest(ROOT/"E21-ABC.pth")==check['bundle']==log["checkpoint_sha256"]
    assert digest(ROOT/"方案锁定.json")==check["lock"]==log["lock_sha256"]
    assert digest(ROOT/"C.json")==log["config_sha256"]
    assert log["recipe"]=="C" and log['backbone_images']==log["n_images"]==700
    val=read(ROOT/"评估"/"scores.json")
    assert val["n"]==315 and val["ids_hash"]==digest(ROOT/"validation_ids.txt")
    j=ROOT.parent/"E21_原始训练权重_700测试评分"/"E21"
    r=ROOT.parent/"E27CR_训练与验证集迭代"/"测试集700最终评分"
    jl=read(j/"scores.json")
    rl=read(r/"测试集成绩.json")
    assert jl["sha256"]==SHA256==read(ROOT/"方案锁定.json")["student"]
    assert rl["checkpoint_sha256"]==read(ROOT/"方案锁定.json")["reference_r"]
    assert jl["truth_sha256"]==rl["truth_sha256"]=="282e6431d745e274814ffe778b8ea465b4cf7e9ebba27d482946c30426aa3285"
    assert digest(data/"split_test.txt")==log["ids_sha256"]==jl["ids_sha256"]==rl["ids_sha256"]
    names=(data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(names))==len(names)==700
    assert jl["n_images"]==rl["n_images"]==700 and rl["recipe"]=="R"
    assert jl["canvas"]==rl["canvas"]==log["canvas"]==512 and jl["precision"]==rl["precision"]==log["precision"]=="FP32"
    folder=root/"predictions"
    check=runpy.run_path(str(data/"check_predictions.py"))["check"]
    check.__globals__.update(PRED_DIR=str(folder/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert check()
    for task in ("detection","segmentation"):
        checker=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert checker(["--data-root",str(data),"--pred-dir",str(folder/task)])==0
    inputs={"J":(j/"joint",jl["modes"]["joint"]),"C":(root,log),"V_R":(r/"R",rl)}
    cache={}
    for code,(where,meta) in inputs.items():
        assert digest(where/"predictions.zip")==meta["package_sha256"] and digest(where/"raw.npz")==meta["raw_sha256"]
        with np.load(where/"raw.npz",allow_pickle=False) as rec:
            assert rec["ids"].tolist()==names and sum(rec["counts"])==len(rec["scores"]) and rec["counts"].max()<=100
            keys=["boxes","labels","scores"]
            dp=[dict(zip(keys,row)) for row in zip(*[np.split(rec[k],rec["counts"].cumsum()[:-1]) for k in keys],strict=True)]
            if code=="J":pred=rec["classes"]
            else:
                policy=read(ROOT/"C.json")["base"] if code=="C" else read(r.parent/"C.json")
                pred=rec["probs"]>=policy["classification"]["thresholds"]
        with zipfile.ZipFile(where/"predictions.zip") as packet:
            members=packet.namelist()
            assert len(set(members))==len(members)==1420 and packet.testzip() is None
            if code=="C":assert all(packet.read(n)==(where/n).read_bytes() for n in members)
            prediction=classes(packet,"predictions/classification/{}_predictions.txt",names)
            assert np.isin(prediction,[-1,1]).all() and np.array_equal(prediction==1,pred)
            xml=[unpack(packet.read(f"predictions/detection/{sid}.xml")) for sid in names]
            masks=[mask(packet,f"predictions/segmentation/{sid}.png") for sid in names]
            cache[code]=prediction,dp,xml,masks
        print(code,"verified",flush=True)
    assert digest(truth)==jl["truth_sha256"]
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
    results={}
    for code,(prediction,dp,xml,masks) in cache.items():
        assert all(m.shape==target.shape and m.max()<=20 for m,target in zip(masks,targets,strict=True))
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
        results[code]=stats
        print(code,*[f"{k}={stats[k]*100:.6f}" for k in ("macro_f1","AP50","AP75","mIoU","mean","integer_mean")],flush=True)
    for code,prior in [("J",jl["scores"]["joint"]),("V_R",rl["scores"]["R"])]:
        mapping={"mAP50":"AP50","export_AP50":"integer_AP50","export_mean":"integer_mean"}
        for k,v in prior.items():
            dest=mapping.get(k,k)
            if dest in results[code]:assert abs(results[code][dest]-v)<1e-10,(code,dest,v,results[code][dest])
    validation={k:val["scores"][k]["validation"] for k in inputs}
    # The latest validation schema also stores counts for false positive and false negative class labels.
    assert {k:v for k,v in validation["V_R"].items() if k not in ("cls_fn","cls_fp")}==rl["validation"]
    j_ref=read(ROOT.parent/"E21与E27_315验证逐图对照"/"summary.json")
    assert j_ref["checkpoint_sha256"]["E21"]==jl["sha256"]
    for k in ("macro_f1","mAP50","mIoU","mean"):
        assert abs(validation["J"]["AP50" if k=="mAP50" else k]-j_ref["metrics"]["E21"]["joint"][k])<1.e-10
    assert abs(validation["C"]["integer_mean"]-read(ROOT/"评估"/"验证集导出核验.json")["C"]["mean"])<1e-10
    for code in inputs:
        assert results[code]["targets"]==1805 and validation[code]["targets"]==676
    output=dict(**log,truth_source=truth.name,truth_sha256=jl["truth_sha256"],scores=results,validation=validation,
        format_checks="passed",n_files=1420,reference_scores_reproduced=True,reference_input_sha256={k:v["raw_sha256"] for k,(w,v) in inputs.items()})
    write(HERE/"测试集成绩.json",output)
    models={"J":"E21 原联合推理","C":"E21 C组（E21C-R）","V_R":"E27C-R"}
    fields={"分类 Macro-F1":"macro_f1","检测 mAP50":"AP50","严格定位 mAP75":"AP75","分割 mIoU":"mIoU","浮点综合分":"mean","XML mAP50":"integer_AP50","XML 综合分":"integer_mean"}
    rows=[];diff=[]
    for group,tab in [("验证集315",validation),("测试集700",results)]:
        for code,m in tab.items():
            rows.append({"数据集":group,"模型":models[code],**{label:100*m[k] for label,k in fields.items()}})
        for ref in ("J","V_R"):
            diff.append({"范围":group,"对照":"E21 C组 减 "+models[ref],**{label:100*(tab["C"][k]-tab[ref][k]) for label,k in fields.items()}})
    for code in models:
        diff.append({"范围":models[code],"对照":"测试减验证",**{label:100*(results[code][k]-validation[code][k]) for label,k in fields.items()}})
    save_csv(HERE/"三模型验证与测试成绩.csv",rows)
    save_csv(HERE/"三模型差值_百分点.csv",diff)
    for record in diff:print(record)
if __name__=="__main__":score()
