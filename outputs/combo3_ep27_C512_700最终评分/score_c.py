"""Final aggregate evaluation of frozen predictions only. No fitting or selection."""
import argparse, csv, hashlib, io, json, runpy, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
VALID=HERE.parent/"combo3_ep27_512逐类分类阈值校准"
PAST=HERE.parent/"combo3_ep27_验证集优化"
sys.path.insert(0,str(PAST/"源码"))
from evaluation import ap_for_boxes, average_f1, NAMES, confusion, mask_scores
metrics=runpy.run_path(str(VALID/"源码/voc_kd_inputs/metrics.py"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def boxes(content,predicted):
    b,l,s=[],[],[]
    for obj in ET.fromstring(content).findall("object"):
        x,y,r,d=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        b.append((x-1,y-1,r,d))
        l.append(NAMES.index(obj.findtext("name"))+1)
        if predicted:
            s.append(float(obj.findtext("confidence")))
    return dict(boxes=np.array(b,dtype=float).reshape(-1,4),labels=np.asarray(l,dtype=int),scores=np.array(s))

def labels(src,path,ids):
    result=[]
    for name in NAMES:
        rows=[s.split() for s in src.read(path.format(name)).decode("utf-8-sig").splitlines() if s.strip()]
        assert [i for i,v in rows]==ids
        result.append([int(v) for i,v in rows])
    return np.array(result).T

def mask(blob):
    with Image.open(io.BytesIO(blob)) as img:
        return np.asarray(img,dtype=np.uint8).copy()

def main(data,truth,root):
    log=json.loads((root/"manifest.json").read_text())
    assert log["recipe"]=="C" and log["n_images"]==700
    assert sha(root/"predictions.zip")==log["package_sha256"]
    assert sha(root/"raw.npz")==log["raw_sha256"]
    assert sha(data/"split_test.txt")==log["ids_sha256"]
    assert sha(HERE/"C.json")==sha(VALID/"C.json")==log["config_sha256"]
    cfg=json.loads((HERE/"C.json").read_text(encoding="utf-8"))
    ids=(data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    files=root/"predictions"
    checker=runpy.run_path(str(data/"check_predictions.py"))["check"]
    checker.__globals__.update(PRED_DIR=str(files/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert checker()
    for task in ("detection","segmentation"):
        check=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert check(["--data-root",str(data),"--pred-dir",str(files/task)])==0
    with np.load(root/"raw.npz",allow_pickle=False) as raw:
        assert raw["ids"].tolist()==ids and len(ids)==len(set(ids))==700
        pred=raw["probs"]>=cfg["classification"]["thresholds"]
        det=[{} for _ in ids]
        for k in ("boxes","scores","labels"):
            for row,arr in zip(det,np.split(raw[k],raw["counts"].cumsum()[:-1]),strict=True):
                row[k]=arr
    with zipfile.ZipFile(root/"predictions.zip") as packet:
        members=packet.namelist()
        assert len(set(members))==len(members)==1420 and packet.testzip() is None
        assert all(packet.read(n)==(root/n).read_bytes() for n in members)
        p=labels(packet,"predictions/classification/{}_predictions.txt",ids)
        assert np.isin(p,[-1,1]).all() and np.array_equal(p==1,pred)
        old=HERE.parent/"combo3_ep27_验证选模与最终预测"/"最终预测"/"shared_512"/"predictions.zip"
        with zipfile.ZipFile(old) as ref:
            equal={task:sum(packet.read(k)==ref.read(k) for k in members if k.startswith(f"predictions/{task}/"))
                   for task in ("detection","segmentation")}
        print("Export verified. Identical to previous shared_512",equal,flush=True)
        xml=[]; gt=[]; masks=[]; targets=[]
        with zipfile.ZipFile(truth) as src:
            y=labels(src,"Classification/{}.txt",ids)
            assert y.shape==(700,20) and np.isin(y,[-1,0,1]).all()
            for sid in ids:
                xml.append(boxes(packet.read(f"predictions/detection/{sid}.xml"),True))
                gt.append(boxes(src.read(f"Annotations/{sid}.xml"),False))
                masks.append(mask(packet.read(f"predictions/segmentation/{sid}.png")))
                targets.append(mask(src.read(f"SegmentationClass/{sid}.png")))
                assert masks[-1].shape==targets[-1].shape and masks[-1].max()<=20
    f=metrics["macro_f1"](pred,y)
    ap,_=metrics["detection_map"](det,gt)
    iou,_=metrics["mean_iou"](masks,targets)
    export_ap=float(ap_for_boxes(xml,gt,unmatched=True).mean())
    matrix=sum(confusion(m,t) for m,t in zip(masks,targets,strict=True))
    np.testing.assert_allclose([f,ap,iou],[average_f1(pred,y).mean(),ap_for_boxes(det,gt).mean(),mask_scores(matrix)[0]],rtol=0,atol=1e-10)
    report=dict(**log,truth_source=truth.name,truth_sha256=sha(truth),identical_files_to_shared512=equal,
                macro_f1=f,mAP50=ap,mIoU=iou,mean=(f+ap+iou)/3,export_AP50=export_ap,export_mean=(f+export_ap+iou)/3,
                format_checks="passed",prediction_file_count=1420)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    (root/"scores.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    with (PAST/"test_selected.csv").open(encoding="utf-8-sig") as src:
        base,=[r for r in csv.DictReader(src) if r["recipe"]=="shared_512" and r["group"]=="all" and r["mode"]=="joint"]
    with (VALID/"三组验证成绩.csv").open(encoding="utf-8-sig") as src:
        val,=[r for r in csv.DictReader(src) if r["方案"]=="C"]
    with (root/"成绩对照.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["数据集","方案","计分方式","分类Macro-F1","检测mAP50","分割mIoU","综合分","来源"])
        writer.writerow(["验证315","C","浮点框",val["Macro-F1"],val["mAP50"],val["mIoU"],val["综合分"],"校准自评记录"])
        for desc,k,g in [("浮点框","mAP50","mean"),("整数框优先匹配未匹配真值","export_AP50","export_mean")]:
            for recipe,values,note in [("共用参数512",base,"历史记录"),("C",report,"本轮最终评分")]:
                writer.writerow(["测试700",recipe,desc,values["macro_f1"],values[k],values["mIoU"],values[g],note])
            print(desc,"C vs archived shared_512, percentage points",100*(report[g]-float(base[g])))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--labels",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    main(args.data,args.labels,args.results)
