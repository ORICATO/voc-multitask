"""Evaluate frozen course configurations on every distinct annotated Penn-Fudan image."""
import argparse
import csv
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dedup11
import evaluate11 as ev
from data import MEAN, STD
from metrics import detection_map
from voc_heads import ImageGeometry, VOC_CLASSES

PERSON = VOC_CLASSES.index("person") + 1
SOURCE = "https://www.cis.upenn.edu/~jshi/ped_html/"
BOX = re.compile(r'Bounding box for object .*?:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)')
CASES = [f"{s}_{m}" for s in ev.STATES for m in ev.MODES]


def inventory(data):
    images = sorted((data / "PNGImages").glob("*.png"))
    assert len(images) == 170
    fields = []
    for i, image in enumerate(images, start=1):
        annotation = data / "Annotation" / image.with_suffix(".txt").name
        mask = data / "PedMasks" / f"{image.stem}_mask.png"
        assert mask.is_file() and annotation.is_file()
        fields.append((i, image, mask, annotation))
    return fields


def screen(data, out, course):
    candidates = inventory(data)
    aliases = out / "dedup" / "numbered"
    aliases.mkdir(parents=True, exist_ok=True)
    names = []
    for i, path, _, _ in candidates:
        alias = aliases / f"{i:04d}.png"
        if not alias.exists():
            os.link(path, alias)
        assert os.path.samefile(path, alias)
        names.append(alias.name)
    dedup11.run(course, aliases, out / "dedup", len(names), names)
    ev.save(out / "dedup" / "id_map.json", {i:path.name for i,path,_,_ in candidates})


def sample(fields, size):
    image_id, image_path, mask_path, annotation = fields
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    w, h = image.size
    geom = ImageGeometry.letterbox((h,w), (size,size), flipped=False)
    rh, rw = geom.resized_size
    left, top = geom.pad_xy
    canvas = np.zeros((size,size,3), dtype=np.float32)
    canvas[top:top+rh,left:left+rw] = np.asarray(image.resize((rw,rh),getattr(Image,"Resampling",Image).BILINEAR), dtype=np.float32) / 255.
    x = torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1)).contiguous()
    with Image.open(mask_path) as source:
        assert source.size == image.size
        mask = np.array(source)
    assert mask.ndim == 2
    txt = annotation.read_text(encoding="latin1")
    assert "Top left pixel co-ordinates : (1, 1)" in txt
    raw_boxes = np.array(BOX.findall(txt), dtype=int).reshape(-1,4)
    count = re.search(r"Objects with ground truth\s*:\s*(\d+)",txt)
    assert count and len(raw_boxes) == int(count.group(1)) > 0
    # Official annotation declares one-based pixel coordinates with included endpoints.
    boxes = raw_boxes.copy()
    boxes[:, :2] -= 1
    assert (boxes[:, 2:] > boxes[:, :2]).all()
    return dict(id=image_id, name=image_path.stem, boxes=boxes.tolist(), mask=mask>0, geo=geom, x=x,
                mask_instances=int(np.count_nonzero(np.unique(mask))),
                warns_unlabelled="not included in the ground truth" in txt)


@torch.inference_mode()
def evaluate(data, out, batch_size):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model, edited, cfg, protocol = ev.load_models()
    excluded = set(map(int,(out/"dedup"/"excluded_ids.txt").read_text().split()))
    fields = [entry for entry in inventory(data) if entry[0] not in excluded]
    archive = data.parent / "PennFudanPed.zip"
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    protocol.update(dataset="Penn-Fudan Pedestrian",source=SOURCE,zip_url=SOURCE+"PennFudanPed.zip",
                    archive_sha256=ev.sha(archive),batch_size=batch_size,canvas=cfg["canvas"],
                    split="All official archive images after course-overlap screening; ordered by filename.",
                    ids=[f[1].stem for f in fields],person_voc_id=PERSON,
                    metric_policy={"image":"Presence recall; all images are positive and other classes are unannotated.",
                    "boxes":"Official one-based inclusive annotation boxes converted to zero-based half-open XYXY. All-point VOC person AP at IoU 0.50, no unannotated-person ignore boxes available.",
                    "mask":"Binary segmentation at original resolution. All annotated instance pixels form person foreground, all other pixels are background. Prediction contains exactly pixels assigned to VOC person. Dataset-level intersection divided by union."},
                    evaluator_sha256=ev.sha(__file__),common_evaluator_sha256=ev.sha(ev.__file__))
    ev.save(out/"protocol.json",protocol)
    rows = []
    started=time.perf_counter()
    for j in range(0,len(fields),batch_size):
        batch=[sample(s,cfg["canvas"]) for s in fields[j:j+batch_size]]
        geos=[s["geo"] for s in batch]
        features=model.backbone(torch.stack([s["x"] for s in batch]).cuda().float())
        records=[dict(id=s["id"],image=s["name"],gt_boxes=s["boxes"],mask_instances=s["mask_instances"],
                      warns_unlabelled=s["warns_unlabelled"],person_pixels=int(s["mask"].sum())) for s in batch]
        for state,head in (("original",model.heads),("edited",edited)):
            outputs=head(features,geos)
            items=head.predict(outputs,geos,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
            for idx,(s,record,item) in enumerate(zip(batch,records,items)):
                joint=ev.rules.apply_selected(item,outputs["segmentation"][idx],geos[idx],protocol["recipe"])
                for mode,p in (("native",item),("joint",joint)):
                    person=p["labels"]==PERSON
                    pred=p["mask"].cpu().numpy()==PERSON
                    gt=s["mask"]
                    assert pred.shape==gt.shape
                    record[f"{state}_{mode}"]=dict(present=bool(p["class_present"][PERSON-1]),boxes=p["boxes"][person].tolist(),
                        scores=p["scores"][person].tolist(),intersection=int((pred&gt).sum()),union=int((pred|gt).sum()),
                        predicted_pixels=int(pred.sum()))
            del outputs,items
        rows.extend(records)
        if j%30==0:
            print("Penn inference",len(rows),"/",len(fields),round(time.perf_counter()-started,1),flush=True)
    predictions=out/"predictions.jsonl"
    with predictions.open("w",encoding="utf-8",newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    gt=[dict(boxes=r["gt_boxes"],labels=np.ones(len(r["gt_boxes"]),int)) for r in rows]
    scores={}
    for case in CASES:
        preds=[dict(boxes=np.array(r[case]["boxes"]).reshape(-1,4),scores=r[case]["scores"],labels=np.ones(len(r[case]["boxes"]),int)) for r in rows]
        _,ap=detection_map(preds,gt,iou_threshold=.5,num_classes=1)
        tp=sum(r[case]["intersection"] for r in rows)
        union=sum(r[case]["union"] for r in rows)
        detected=sum(r[case]["present"] for r in rows)
        scores[case]=dict(image_recall_pct=100*detected/len(rows),AP50_pct=100*ap[0],person_IoU_pct=100*tp/union,
                          image_person_hits=detected,number_predictions=sum(len(r[case]["boxes"]) for r in rows),
                          intersection=tp,union=union)
    assert all(r["original_native"]["present"]==r["edited_native"]["present"] for r in rows)
    result=dict(original_images=170,images_tested=len(rows),excluded_ids=sorted(excluded),
                annotated_boxes=sum(len(r["gt_boxes"]) for r in rows),annotated_mask_instances=sum(r["mask_instances"] for r in rows),
                images_with_unlabelled_warning=sum(r["warns_unlabelled"] for r in rows),scores=scores,
                prediction_sha256=ev.sha(predictions),elapsed_seconds=round(time.perf_counter()-started,2))
    ev.save(out/"scores.json",result)
    with (out/"scores.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("case",*scores[CASES[0]]));writer.writeheader()
        writer.writerows(dict(case=k,**v) for k,v in scores.items())
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"PennFudanPed")
    cli.add_argument("--out",type=Path,default=HERE/"output")
    cli.add_argument("--course",type=Path,default=ev.PROJECT/"VOCdataset")
    cli.add_argument("--batch",type=int,default=2)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    screen(args.data,args.out,args.course)
    evaluate(args.data,args.out,args.batch)
