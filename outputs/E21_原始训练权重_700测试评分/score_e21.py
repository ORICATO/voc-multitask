"""Aggregate evaluation after freezing both output packages. Does not launch inference."""
from pathlib import Path
import argparse, csv, json, runpy, sys, zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
C=HERE.parent/"combo3_ep27_C512_700最终评分"
sys.path.insert(0,str(C))
from score_c import labels,boxes,mask,sha,metrics,ap_for_boxes,average_f1,confusion,mask_scores

def read_predictions(path,info,data,ids):
    assert sha(path/"predictions.zip")==info["package_sha256"]
    assert sha(path/"raw.npz")==info["raw_sha256"]
    files=path/"predictions"
    checker=runpy.run_path(str(data/"check_predictions.py"))["check"]
    checker.__globals__.update(PRED_DIR=str(files/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert checker()
    for task in ("detection","segmentation"):
        check=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert check(["--data-root",str(data),"--pred-dir",str(files/task)])==0
    with np.load(path/"raw.npz",allow_pickle=False) as raw:
        assert raw["ids"].tolist()==ids
        pred=raw["classes"]
        det=[{} for _ in ids]
        for k in ("boxes","scores","labels"):
            for row,arr in zip(det,np.split(raw[k],raw["counts"].cumsum()[:-1]),strict=True):
                row[k]=arr
    with zipfile.ZipFile(path/"predictions.zip") as packet:
        members=packet.namelist()
        assert len(set(members))==len(members)==1420 and packet.testzip() is None
        assert all(packet.read(n)==(path/n).read_bytes() for n in members)
        p=labels(packet,"predictions/classification/{}_predictions.txt",ids)
        assert np.isin(p,[-1,1]).all() and np.array_equal(p==1,pred)
        xml=[boxes(packet.read(f"predictions/detection/{sid}.xml"),True) for sid in ids]
        masks=[mask(packet.read(f"predictions/segmentation/{sid}.png")) for sid in ids]
    return pred,det,xml,masks

def main(args):
    root=args.results
    logs=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    ref=json.loads((C/"C512/scores.json").read_text(encoding="utf-8"))
    assert logs["n_images"]==700 and logs["epoch"]==21 and set(logs["modes"])=={"native","joint"}
    assert sha(args.data/"split_test.txt")==logs["ids_sha256"]==ref["ids_sha256"]
    ids=(args.data/"split_test.txt").read_text(encoding="utf-8-sig").split()
    assert len(set(ids))==len(ids)==700
    pred={k:read_predictions(root/k,v,args.data,ids) for k,v in logs["modes"].items()}
    assert sha(args.labels)==ref["truth_sha256"]
    with zipfile.ZipFile(args.labels) as src:
        y=labels(src,"Classification/{}.txt",ids)
        assert y.shape==(700,20) and np.isin(y,[-1,0,1]).all()
        gt=[boxes(src.read(f"Annotations/{sid}.xml"),False) for sid in ids]
        targets=[mask(src.read(f"SegmentationClass/{sid}.png")) for sid in ids]
    scores={}
    for mode,(p,det,xml,masks) in pred.items():
        assert all(a.shape==b.shape and a.max()<=20 for a,b in zip(masks,targets,strict=True))
        f=metrics["macro_f1"](p,y)
        ap,_=metrics["detection_map"](det,gt)
        iou,_=metrics["mean_iou"](masks,targets)
        export_ap=float(ap_for_boxes(xml,gt,unmatched=True).mean())
        matrix=sum(confusion(m,t) for m,t in zip(masks,targets,strict=True))
        np.testing.assert_allclose([f,ap,iou],[average_f1(p,y).mean(),ap_for_boxes(det,gt).mean(),mask_scores(matrix)[0]],rtol=0,atol=1e-10)
        scores[mode]=dict(macro_f1=f,mAP50=ap,mIoU=iou,mean=(f+ap+iou)/3,
                          export_AP50=export_ap,export_mean=(f+export_ap+iou)/3,
                          format_checks="passed",prediction_file_count=1420)
    report=dict(**logs,truth_source=args.labels.name,truth_sha256=ref["truth_sha256"],scores=scores)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    (root/"scores.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    with (root/"700张测试成绩.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["模型及模式","测试图像数","分类Macro-F1","浮点框mAP50","分割mIoU","浮点框综合分","导出整数框mAP50","导出整数框综合分","来源"])
        for name,val,note in [("E21 原生",scores["native"],"本轮实测"),("E21 联合",scores["joint"],"本轮实测"),("E27 方案C 联合",ref,"既有复评记录")]:
            writer.writerow([name,700,*[val[k] for k in ["macro_f1","mAP50","mIoU","mean","export_AP50","export_mean"]],note])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","labels","results"):p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
