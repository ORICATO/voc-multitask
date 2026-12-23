"""Training-only sensitivity checks by annotation difficulty and exclusion of pottedplant."""
import argparse
import csv
import json
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def size(frac):
    return "small" if frac < .05 else "medium" if frac < .20 else "large"


def summarize(rows):
    states = Counter(r["status"] for r in rows)
    loc = [r for r in rows if r["status"] == "localization"]
    return dict(n=len(rows), images=len({r["image_id"] for r in rows}),
                matched=states["matched"], localization=states["localization"],
                competition=states["competition"], uncovered=states["uncovered"],
                wrong_class_iou50_among_uncovered=sum(float(r["best_other_iou"]) >= .5 for r in rows if r["status"]=="uncovered"),
                median_log_width_ratio_localization=statistics.median(float(r["log_w"]) for r in loc) if loc else None,
                median_log_height_ratio_localization=statistics.median(float(r["log_h"]) for r in loc) if loc else None)


def main(raw, data, dest):
    det=load_csv(raw/"det.csv")
    seg=load_csv(raw/"seg.csv")
    classification=load_csv(raw/"cls.csv")
    dif={}
    for iid in {r["image_id"] for r in det}:
        xml=ET.parse(data/"trainval/trainval_annotations"/(iid+".xml"))
        for i,obj in enumerate(xml.findall("object")):
            flag=obj.findtext("difficult")
            dif[iid,i]=(obj.findtext("name"), None if flag is None else int(flag))
    for row in det:
        name,hard=dif[row["image_id"],int(row["box_index"])]
        assert name==row["class_name"]
        row["difficult"]=hard
        row["size"]=size(float(row["area_frac"]))
    classes=sorted({r["class_name"] for r in det})
    result={"difficult_field_available":sum(r["difficult"] is not None for r in det)}
    for group,rows in [("all",det),("no_plant",[r for r in det if r["class_name"]!="pottedplant"])]:
        sizes={s:summarize([r for r in rows if r["size"]==s]) for s in ("small","medium","large")}
        paired={}
        for name in classes:
            single=[r for r in rows if r["class_name"]==name]
            bins=[summarize([r for r in single if r["size"]==s]) for s in ("small","large")]
            if min(entry["images"] for entry in bins)<10:
                continue
            small,large=bins
            paired[name]={k:100*(small[k]/small["n"]-large[k]/large["n"]) for k in ("localization","uncovered")}
        result[group]=dict(sizes=sizes,eligible=len(paired),paired_differences=paired,
                           small_worse={k:sum(r[k]>0 for r in paired.values()) for k in ("localization","uncovered")})
    result["seg_excluding_plant"]={}
    for s in ("small","medium","large"):
        subset=[r for r in seg if r["class_name"]!="pottedplant" and size(float(r["area_frac"]))==s]
        result["seg_excluding_plant"][s]={k:sum(int(r[k]) for r in subset) for k in ("gt_px","bg_px","correct_px","wrong_fg_px")}
    result["cls_counts"]={k:sum(int(r["label"])==target and int(r["pred"])==guess for r in classification)
                          for k,(target,guess) in {"fp":(-1,1),"tn":(-1,0),"tp":(1,1),"fn":(1,0)}.items()}
    result["near_box_strata"]={}
    for lower in (.10,.25,.40):
        subset=[r for r in det if r["status"]=="localization" and float(r["ref_iou"])>=lower]
        result["near_box_strata"][str(lower)]={s:summarize([r for r in subset if r["size"]==s])
                                              for s in ("small","medium","large")}
    result["exploratory_within_small"]={}
    for lower,upper in ((0,.005),(.005,.01),(.01,.05)):
        subset=[r for r in det if lower<=float(r["area_frac"])<upper]
        result["exploratory_within_small"][f"[{lower},{upper})"]=summarize(subset)
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","data","dest"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.raw,args.data,args.dest)
