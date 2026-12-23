"""Use the course format checkers. Only the ID list, original image sizes and predictions are needed."""
import argparse
import csv
import hashlib
import json
import runpy
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def verify(data, name, lock):
    dest=ROOT/"最终预测"/name
    files=dest/"predictions"
    status=json.loads((dest/"export.json").read_text(encoding="utf-8"))
    assert status["selection_sha256"]==lock
    assert status["ids_sha256"]==hashlib.sha256((data/"split_test.txt").read_bytes()).hexdigest()
    assert status["images"]==status["images_seen_by_backbone"]==700
    assert status["package_sha256"]==hashlib.sha256((dest/"predictions.zip").read_bytes()).hexdigest()
    checker=runpy.run_path(str(data/"check_predictions.py"))["check"]
    checker.__globals__.update(PRED_DIR=str(files/"classification"),SPLIT_TEST=str(data/"split_test.txt"))
    assert checker()
    for task in ("detection","segmentation"):
        main=runpy.run_path(str(data/f"check_{task}_predictions.py"))["main"]
        assert main(["--data-root",str(data),"--pred-dir",str(files/task)])==0
    with zipfile.ZipFile(dest/"predictions.zip") as archive:
        members=archive.namelist()
        assert len(set(members))==len(members)==1420 and archive.testzip() is None
        assert [sum(n.startswith("predictions/"+folder+"/") for n in members)
                for folder in ("classification","detection","segmentation")]==[20,700,700]
        assert all(archive.read(n)==(dest/n).read_bytes() for n in members)
    return {"方案":name,"图像数":700,"分类文件":20,"检测文件":700,"分割文件":700,
            "格式检查":"通过","压缩包校验":"通过","SHA256":status["package_sha256"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--only")
    args=parser.parse_args()
    raw=(ROOT/"selected.json").read_bytes()
    selected=json.loads(raw)["plans"]
    if args.only and args.only not in selected:
        parser.error("Expected a previously locked recipe")
    entries=[]
    for name in selected:
        if args.only and args.only!=name:
            continue
        print("Checking",name,flush=True)
        entries.append(verify(args.data,name,hashlib.sha256(raw).hexdigest()))
    if not args.only:
        with (ROOT/"格式检查.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=tuple(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    print("Verified",len(entries),"prediction packages.",flush=True)
