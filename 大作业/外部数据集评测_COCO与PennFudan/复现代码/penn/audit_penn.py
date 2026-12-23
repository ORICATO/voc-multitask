"""Recompute the four person-only scores from persisted predictions and original annotations."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "PennFudanPed"
OUT = HERE / "output"
BOX = re.compile(r'Bounding box for object .*?:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)')


def ap50(records, count):
    used = set()
    precision = []
    recalls = []
    hits = 0
    for i, (_,name,pred,gt) in enumerate(sorted(records,key=lambda item:-item[0]), 1):
        sizes = np.maximum(0, np.minimum(pred[2:],gt[:,2:])-np.maximum(pred[:2],gt[:,:2]))
        intersect = np.prod(sizes, axis=1)
        iou = intersect / (np.prod(pred[2:]-pred[:2]) + np.prod(gt[:,2:] - gt[:,:2],axis=1) - intersect)
        target = int(np.argmax(iou))
        if iou[target] >= .5 and (name,target) not in used:
            used.add((name,target))
            hits += 1
            recalls.append(i-1)
        precision.append(hits/i)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return 100*sum(envelope[k] for k in recalls)/count, hits


def audit():
    rows=[json.loads(line) for line in (OUT/"predictions.jsonl").read_bytes().splitlines()]
    scorefile=json.loads((OUT/"scores.json").read_bytes())
    assert len(rows)==len(set(r['image'] for r in rows))==170
    assert scorefile["prediction_sha256"]==hashlib.sha256((OUT/"predictions.jsonl").read_bytes()).hexdigest()
    added=[s.split() for s in (DATA/"added-object-list.txt").read_text().splitlines() if s.strip() and not s.startswith("#")]
    assert len(added)==len(set(map(tuple,added)))==78
    files_with_additions={Path(f).stem for f,_ in added}
    annotations={(Path(f).stem,int(i)) for f,i in added}
    all_objects=set()
    actual_pixels=0
    total_boxes=0
    for r in rows:
        name=r["image"]
        with Image.open(DATA/"PedMasks"/f"{name}_mask.png") as im:
            pix=np.array(im)
        ids=set(np.unique(pix))-{0}
        all_objects.update((name,int(i)) for i in ids)
        txt=(DATA/"Annotation"/f"{name}.txt").read_text(encoding="latin1")
        b=np.array(BOX.findall(txt),int)
        b[:,:2]-=1
        assert b.tolist()==r["gt_boxes"] and len(ids)==len(b)
        assert r["person_pixels"]==int((pix>0).sum())
        actual_pixels+=r["person_pixels"]
        total_boxes+=len(b)
    assert annotations <= all_objects
    with zipfile.ZipFile(DATA.parent/"PennFudanPed.zip") as arch:
        assert arch.testzip() is None
    result=dict(dataset_source="https://www.cis.upenn.edu/~jshi/ped_html/",
                archive_sha256=hashlib.sha256((DATA.parent/"PennFudanPed.zip").read_bytes()).hexdigest(),
                archive_bytes=(DATA.parent/"PennFudanPed.zip").stat().st_size,zip_crc_passed=True,
                original_paper_objects=total_boxes-len(added),release_new_objects=len(added),release_images_with_additions=len(files_with_additions),
                release_objects=total_boxes,release_images=len(rows),foreground_true_pixels=actual_pixels,
                official_readme="For the release the authors added annotations for smaller and heavily occluded pedestrians originally omitted. Per-image annotation headers still note that some very small or heavily occluded people may be unlisted.",
                rights="Official readme retains copyright and restricts reposting. Download original files from the authors.",
                independent_check={})
    for case,base in scorefile["scores"].items():
        records=[]
        it=un=pr=detected=0
        for r in rows:
            p=r[case]
            gt=np.array(r["gt_boxes"])
            records.extend((float(s),r["image"],np.array(b),gt) for s,b in zip(p["scores"],p["boxes"],strict=True))
            it+=p["intersection"];un+=p["union"];pr+=p["predicted_pixels"];detected+=p["present"]
            assert p["union"]==r["person_pixels"]+p["predicted_pixels"]-p["intersection"]
        ap,box_tp=ap50(records,total_boxes)
        metrics=[100*detected/len(rows),ap,100*it/un]
        assert np.allclose(metrics,[base[k] for k in ("image_recall_pct","AP50_pct","person_IoU_pct")],rtol=0,atol=1e-10)
        result["independent_check"][case]=dict(image_hits=detected,AP50_pct=ap,box_tp=box_tp,box_fp=len(records)-box_tp,
            segmentation_tp=it,segmentation_fp=pr-it,segmentation_fn=actual_pixels-it,person_IoU_pct=100*it/un)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    audit()
