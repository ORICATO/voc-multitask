"""Export and score *only* the preselected candidates, with exact file-format replay."""
import csv
import hashlib
import json
import runpy
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cache_raw import setup
from evaluation import COURSE, DATA, METRICS, NAMES, OUT, ROOT, WEIGHT, save_csv, save_json
from paired import interval_report, measure
from quality import load_models
from run_combo3 import SHA256, export_image, load_model, read_test_truth
from validate import run_size, summarize


def export_predictions(folder, predictions, ids):
    for subfolder in ("classification","detection","segmentation"):
        (folder/subfolder).mkdir(parents=True,exist_ok=True)
    omitted=0
    for image_id,record in zip(ids,predictions,strict=True):
        omitted+=export_image(folder,image_id,record["mask"].shape,record)
    for i,category in enumerate(NAMES):
        labels="".join(f"{sid}  1\n" if row["class_present"][i] else f"{sid} -1\n"
                       for sid,row in zip(ids,predictions,strict=True))
        (folder / "classification" / f"{category}_predictions.txt").write_text(labels,encoding="utf-8",newline="\n")
    return omitted


def read_export(folder,ids):
    cls=[]
    for name in NAMES:
        rows=(folder/"classification"/f"{name}_predictions.txt").read_text(encoding="utf-8").splitlines()
        fields=[s.split() for s in rows]
        assert [f[0] for f in fields]==ids
        cls.append([int(r[1])==1 for r in fields])
    predictions=[]
    for i,sid in enumerate(ids):
        root=ET.parse(folder/"detection"/f"{sid}.xml").getroot()
        boxes,labels,scores=[],[],[]
        for box in root.findall("object"):
            xmin,ymin,xmax,ymax=[int(box.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
            boxes.append([xmin-1,ymin-1,xmax,ymax])
            labels.append(NAMES.index(box.findtext("name"))+1)
            scores.append(float(box.findtext("confidence")))
        with Image.open(folder/"segmentation"/f"{sid}.png") as file:
            mask=np.asarray(file,dtype=np.uint8).copy()
        predictions.append({"boxes":np.asarray(boxes,dtype=np.float64).reshape(-1,4),
                            "labels":np.asarray(labels,dtype=np.int64),"scores":np.array(scores),
                            "class_present":np.array([row[i] for row in cls]),"mask":mask})
    return predictions


def verify_format(folder):
    cls=runpy.run_path(str(DATA/"check_predictions.py"))["check"]
    cls.__globals__.update(PRED_DIR=str(folder/"classification"),SPLIT_TEST=str(DATA/"split_test.txt"))
    assert cls() and len(list((folder/"classification").iterdir()))==20
    for task in ("detection","segmentation"):
        check=runpy.run_path(str(DATA/f"check_{task}_predictions.py"))["main"]
        assert check(["--data-root",str(DATA),"--pred-dir",str(folder/task)])==0
        assert len(list((folder/task).iterdir()))==700


def save_package(folder):
    temporary=folder.parent/"predictions.pending.zip"
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path,path.relative_to(folder.parent).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        image_count=len(list((folder/"segmentation").glob("*.png")))
        assert archive.testzip() is None and len(archive.namelist())==20+2*image_count
    temporary.replace(folder.parent/"predictions.zip")


def main():
    setup()
    locked_path=OUT/"selected.json"
    raw=locked_path.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    locked=json.loads(raw)
    assert locked["checkpoint_sha256"]==SHA256 and set(locked["plans"])==set(locked["validation_results"])
    for key,digest in locked["auxiliary_sha256"].items():
        assert hashlib.sha256((OUT/f"box_{key}.txt").read_bytes()).hexdigest()==digest
    print("Selected before test",list(locked["plans"]),"SHA256",sha,flush=True)
    export_root=OUT/"入选结果"
    export_root.mkdir(exist_ok=True)
    model,_=load_model(WEIGHT,torch.device("cuda"))
    quality=load_models()
    ids=(DATA/"split_test.txt").read_text(encoding="utf-8-sig").split()
    labels=COURSE/"VOC700训练集.zip"
    with zipfile.ZipFile(labels) as archive:
        assert len(set(ids))==700 and archive.read("split_test.txt").decode("utf-8-sig").split()==ids
    truth=read_test_truth(labels,ids)
    groups={"all":list(range(len(ids)))}
    for name,plan in locked["plans"].items():
        folder=export_root/name
        if (folder/"verified.json").exists():
            saved=json.loads((folder/"verified.json").read_text(encoding="utf-8"))
            assert saved["selection_sha256"]==sha
            continue
        start=time.monotonic()
        pair=run_size(model,{name:plan},ids,plan["size"],quality,test=True)[name]
        if locked_path.read_bytes()!=raw:
            raise RuntimeError("The selection lock changed during inference")
        elapsed=time.monotonic()-start
        folder.mkdir(exist_ok=True)
        scores=[]
        per_class=[]
        for mode,records in pair.items():
            measured,stats=summarize(truth,records,groups,name,check=True)
            scores.append({"mode":mode,**measured[0]})
            per_class.extend({"mode":mode,**r} for r in stats)
        dropped=export_predictions(folder/"predictions",pair["joint"],ids)
        joint=next(r for r in scores if r["mode"]=="joint")
        print("700 local",name,{k:round(joint[k],6) for k in METRICS},flush=True)
        writeup={"recipe":name,"selection_sha256":sha,"inference_seconds_including_io":elapsed,
                 "n_images":len(ids),"integer_boxes_omitted":dropped,"scores":scores}
        save_json(folder/"scores.json",writeup)
        save_csv(folder/"per_class.csv",per_class)
        del pair
        verify_format(folder/"predictions")
        restored=read_export(folder/"predictions",ids)
        actual,_=summarize(truth,restored,groups,name)
        for k in ("macro_f1","mIoU","export_AP50","export_mean"):
            assert abs(joint[k]-actual[0][k])<1.e-10, (name,k,joint[k],actual[0][k])
        save_package(folder/"predictions")
        writeup.update({"readback":actual[0],"verified":True})
        save_json(folder/"verified.json",writeup)
        del restored
    previous=ROOT/"outputs"/"combo3_ep27_NMS050"/"joint"/"predictions"
    baseline=read_export(previous,ids)
    baseline_xml=summarize(truth,baseline,groups,"hard050")[0][0]
    distributions={"hard050":measure(baseline,truth)}
    del baseline
    reports=[]
    for name in locked["plans"]:
        folder=export_root/name
        verified=json.loads((folder/"verified.json").read_text(encoding="utf-8"))
        reports.extend(verified["scores"])
        restored=read_export(folder/"predictions",ids)
        distributions[name]=measure(restored,truth)
        np.testing.assert_allclose(distributions[name][0],[verified["readback"][k] for k in METRICS],atol=1.e-10)
        del restored
    save_json(OUT/"archived_baseline_xml.json",baseline_xml)
    save_csv(OUT/"test_selected.csv",reports)
    save_csv(OUT/"test_paired_xml.csv",interval_report("test700_xml",distributions,"hard050"))
    print("Finished test evaluation and readback for the locked shortlist.",flush=True)


if __name__=="__main__":
    main()
