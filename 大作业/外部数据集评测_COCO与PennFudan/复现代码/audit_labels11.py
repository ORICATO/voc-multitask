"""Verify COCO label/area conventions, independent decoding, and course preprocessing."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from coco_voc11 import COCOVoc20, COCO_TO_VOC, VOC_NAMES, image_targets, mask_utils, semantic_mask


def check_synthetic():
    h, w = 5, 8
    annotations = []
    def annotation(coco, x, y, width, height, crowd=0, kind="polygon"):
        mask=np.zeros((h,w),np.uint8)
        mask[y:y+height,x:x+width]=1
        if kind=="polygon":
            segmentation=[[x,y,x+width,y,x+width,y+height,x,y+height]]
        elif kind=="compressed":
            rle=mask_utils.encode(np.asfortranarray(mask))
            segmentation={"size":[h,w],"counts":rle["counts"].decode("ascii")}
        elif kind=="uncompressed":
            counts, old=[0],0
            for label in mask.ravel(order="F"):
                if label != old:
                    old=label
                    counts.append(0)
                counts[-1]+=1
            segmentation={"size":[h,w],"counts":counts}
        annotations.append(dict(id=len(annotations),category_id=coco,
                                bbox=[x,y,width,height],segmentation=segmentation,iscrowd=crowd))
    annotation(1,0,0,4,3)
    annotation(1,1,1,4,3,kind="compressed")
    annotation(3,3,0,2,2,kind="uncompressed")
    annotation(8,0,0,1,1)  # non-VOC truck
    annotation(18,1,2,1,2,crowd=1,kind="compressed")
    expected=np.array([[255,15,15,255,7,0,0,0],
                       [15,15,15,255,255,0,0,0],
                       [15,255,15,15,15,0,0,0],
                       [0,255,15,15,15,0,0,0],
                       [0,0,0,0,0,0,0,0]],np.uint8)
    for anns in (annotations,annotations[::-1]):
        assert np.array_equal(semantic_mask(anns,h,w),expected)
        obj=image_targets(anns,h,w)
        assert obj["class_labels"][14]==1 and obj["class_labels"][6]==1 and obj["class_labels"][11]==0
        assert sorted(obj["original_labels"].tolist())==[7,15,15]
        assert obj["crowd_labels"].tolist()==[12]
    same = {**annotations[-1], "category_id": 1}
    for anns in ([same,annotations[0]], [annotations[0],same]):
        assert image_targets(anns,h,w)["class_labels"][14] == 1
    assert (image_targets([],h,w)["class_labels"]==-1).all()
    assert not semantic_mask([],h,w).any()


def check_real(data, sample_ids):
    from data import VOCMultiTask
    from pycocotools.coco import COCO
    # A separate reference uses per-pixel votes, one full mask per annotation.
    oracle=COCO()
    for i in sample_ids:
        j=data.ids.index(i)
        row=data.images[i]
        h,w=row["height"],row["width"]
        oracle.imgs={i:row}
        cube=np.zeros((21,h,w),bool)
        ignored=np.zeros((h,w),bool)
        for ann in data.anns[i]:
            mask=oracle.annToMask(ann).astype(bool)
            c=COCO_TO_VOC.get(ann["category_id"])
            if c is None or ann["iscrowd"]:
                ignored |= mask
            else:
                cube[c]|=mask
        oracle_sem=cube.argmax(axis=0).astype(np.uint8)
        oracle_sem[ignored|(cube.sum(axis=0)>1)]=255
        sample=data[j]
        assert np.array_equal(sample["original_mask"].numpy(),oracle_sem)
        # Feed the exact same JPEG through the original VOC course loader.
        with tempfile.TemporaryDirectory() as test:
            import shutil
            path=Path(test)/"trainval"
            for folder in ("trainval_images","trainval_segmentations","trainval_annotations","trainval_classification"):
                (path/folder).mkdir(parents=True)
            shutil.copyfile(data.image_dir/row["file_name"],path/"trainval_images"/"check.jpg")
            Image.fromarray(oracle_sem).save(path/"trainval_segmentations"/"check.png")
            (path/"trainval_annotations"/"check.xml").write_text("<annotation></annotation>")
            for c in VOC_NAMES:
                (path/"trainval_classification"/(c+"_trainval.txt")).write_text("check -1\n")
            course=VOCMultiTask(test,["check"],train=False,canvas=data.canvas,with_original=True)[0]
            assert torch.equal(sample["image"],course["image"]) and sample["geometry"]==course["geometry"]


def pixel_counts(data, path):
    """Alternative per-instance implementation to audit all confusion-matrix row sums."""
    from pycocotools.coco import COCO
    oracle=COCO()
    oracle.imgs=data.images
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["image_id","background",*VOC_NAMES,"void"])
        for i in data.ids:
            row=data.images[i]
            h,w=row["height"],row["width"]
            assigned=np.zeros((h,w),np.uint8)
            invalid=np.zeros((h,w),bool)
            for ann in data.anns[i]:
                m=oracle.annToMask(ann).view(np.bool_)
                c=COCO_TO_VOC.get(ann["category_id"])
                if c is None or ann["iscrowd"]:
                    invalid |= m
                    continue
                prev=assigned[m]
                invalid[m] |= (prev!=0)&(prev!=c)
                assigned[m]=c
            assigned[invalid]=255
            hist=np.bincount(assigned.reshape(-1),minlength=256)
            assert hist.sum()==h*w
            writer.writerow([i,*hist[:21].tolist(),int(hist[255])])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",type=Path)
    parser.add_argument("--annotations",type=Path)
    parser.add_argument("--course-code",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--pixel-csv",type=Path, help="Independent annotation-only pixel counts for every ID")
    args=parser.parse_args()
    check_synthetic()
    print("SYNTHETIC_PASS")
    if args.pixel_csv:
        data=COCOVoc20("",args.annotations)
        pixel_counts(data,args.pixel_csv)
        print("PIXEL_AUDIT",len(data))
    if args.images:
        import sys
        sys.path.insert(0,str(args.course_code))
        data=COCOVoc20(args.images,args.annotations)
        assert len(data)==5000 and len(data.voc_names)==20
        sample_ids=[data.ids[idx] for idx in (0,99,1599,2999,4999)]
        check_real(data,sample_ids)
        result=dict(synthetic_pass=True, exact_course_input_ids=sample_ids, independent_mask_check_ids=sample_ids,
                    annotation_stats=data.annotation_stats())
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        print("REAL_PASS",sample_ids)
