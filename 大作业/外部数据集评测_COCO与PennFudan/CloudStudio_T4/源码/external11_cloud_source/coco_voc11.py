"""Adapt official COCO instances annotations to the frozen VOC multitask evaluator."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_VENDOR = Path(__file__).resolve().parent / "vendor"
if _VENDOR.is_dir():
    sys.path.insert(0, str(_VENDOR))
from pycocotools import mask as mask_utils


# The target ID is the position in this table (starting at 1).
MAPPING = (
    ("aeroplane",5,"airplane"), ("bicycle",2,"bicycle"), ("bird",16,"bird"),
    ("boat",9,"boat"), ("bottle",44,"bottle"), ("bus",6,"bus"), ("car",3,"car"),
    ("cat",17,"cat"), ("chair",62,"chair"), ("cow",21,"cow"),
    ("diningtable",67,"dining table"), ("dog",18,"dog"), ("horse",19,"horse"),
    ("motorbike",4,"motorcycle"), ("person",1,"person"),
    ("pottedplant",64,"potted plant"), ("sheep",20,"sheep"), ("sofa",63,"couch"),
    ("train",7,"train"), ("tvmonitor",72,"tv"),
)
VOC_NAMES = tuple(row[0] for row in MAPPING)
COCO_TO_VOC = {row[1]: i for i, row in enumerate(MAPPING, start=1)}
POLICY = {
    "classification": "Regular mapped instances give label +1. Mapped crowd-only categories give 0 (ignored); remaining categories give -1, including on images with no mapped objects.",
    "detection": "Mapped regular boxes are positive. Same-class crowd boxes are supplied separately for ignoring otherwise unmatched detections by IoA at the evaluation threshold. Other categories have no mapped positive boxes.",
    "segmentation": "Original-resolution COCO polygons and RLE use the pycocotools rasterizer. All crowd masks, labelled non-VOC masks, and overlaps between different mapped foreground categories are void (255). Same-class overlap remains its category. Other pixels are background (0).",
    "image": "RGB conversion without EXIF transformation; the course ImageGeometry letterbox, PIL bilinear resize, zero-black padding, and course RGB MEAN/STD. No flip.",
}


def _rle(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        if not seg:
            raise ValueError(f"Annotation with no segmentation: {ann['id']}")
        return mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    if list(seg["size"]) != [h, w]:
        raise ValueError(f"RLE size mismatch in {ann['id']}")
    if isinstance(seg["counts"], list):
        return mask_utils.frPyObjects(seg, h, w)
    return seg


def semantic_mask(anns, h, w):
    per_class = defaultdict(list)
    for ann in anns:
        target = COCO_TO_VOC.get(ann["category_id"], 255)
        if ann.get("iscrowd", 0):
            target = 255
        per_class[target].append(_rle(ann, h, w))
    mask = np.zeros((h, w), dtype=np.uint8)
    # Each category is already merged. A previously marked pixel consequently
    # belongs to another class; once void it cannot return to a valid class.
    for target, rles in per_class.items():
        if target != 255:
            hit = mask_utils.decode(mask_utils.merge(rles)).view(np.bool_)
            mask[hit] = np.where(mask[hit] == 0, target, 255)
    if 255 in per_class:
        hit = mask_utils.decode(mask_utils.merge(per_class[255])).view(np.bool_)
        mask[hit] = 255
    return mask


def image_targets(anns, h, w):
    boxes, classes = [], []
    crowds, crowd_classes = [], []
    presence = np.full(20, -1, dtype=np.int64)
    for ann in anns:
        target = COCO_TO_VOC.get(ann["category_id"])
        if target is None:
            continue
        x, y, width, height = ann["bbox"]
        xyxy = [max(0.,x), max(0.,y), min(float(w), x+width), min(float(h), y+height)]
        if not (xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]):
            raise ValueError(f"Invalid mapped annotation box: {ann['id']}")
        if ann.get("iscrowd", 0):
            crowds.append(xyxy)
            crowd_classes.append(target)
            presence[target-1] = max(presence[target-1], 0)
        else:
            boxes.append(xyxy)
            classes.append(target)
            presence[target-1] = 1
    return {
        "class_labels": torch.from_numpy(presence),
        "original_boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1,4),
        "original_labels": torch.tensor(classes, dtype=torch.long),
        "crowd_boxes": torch.tensor(crowds, dtype=torch.float32).reshape(-1,4),
        "crowd_labels": torch.tensor(crowd_classes, dtype=torch.long),
    }


class COCOVoc20(torch.utils.data.Dataset):
    voc_names = VOC_NAMES

    def __init__(self, image_dir, annotation_json, ids=None, canvas=512):
        self.image_dir = Path(image_dir)
        self.canvas = canvas
        data = json.loads(Path(annotation_json).read_bytes())
        names = {cat["id"]:cat["name"] for cat in data["categories"]}
        for _, tag, coco_name in MAPPING:
            if names.get(tag) != coco_name:
                raise ValueError(f"COCO category {tag}: expected {coco_name}, found {names.get(tag)}")
        self.images = {row["id"]:row for row in data["images"]}
        self.ids = sorted(self.images) if ids is None else [int(i) for i in ids]
        if not (len(set(self.ids)) == len(self.ids) and set(self.ids) <= set(self.images)):
            raise ValueError("An input COCO ID is repeated or absent from the annotations.")
        self.anns = defaultdict(list)
        for ann in data["annotations"]:
            self.anns[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        from data import MEAN, STD
        from voc_heads import ImageGeometry, VOC_CLASSES
        assert tuple(VOC_CLASSES) == VOC_NAMES
        image_id = self.ids[index]
        row = self.images[image_id]
        with Image.open(self.image_dir/row["file_name"]) as src:
            image = src.convert("RGB")
        w, h = image.size
        if (w, h) != (row["width"], row["height"]):
            raise ValueError(f"Wrong decoded image dimensions for {image_id}")
        geo = ImageGeometry.letterbox((h,w), (self.canvas,self.canvas), flipped=False)
        rh, rw = geo.resized_size
        left, top = geo.pad_xy
        canvas = np.zeros((self.canvas, self.canvas, 3), dtype=np.float32)
        canvas[top:top+rh,left:left+rw] = np.asarray(image.resize((rw,rh),getattr(Image,"Resampling",Image).BILINEAR), dtype=np.float32)/255.
        pixels = torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1)).contiguous()
        anns = self.anns[image_id]
        return {
            "image_id": image_id, "image": pixels, "geometry": geo, "original_size": (h,w),
            "original_mask": torch.from_numpy(semantic_mask(anns,h,w)),
            **image_targets(anns,h,w),
        }

    def annotation_stats(self):
        labels = Counter()
        positive = Counter()
        crowd = Counter()
        crowd_only = Counter()
        annotated = 0
        images_with_positive = 0
        for i in self.ids:
            row=self.images[i]
            anns=self.anns[i]
            target=image_targets(anns,row["height"],row["width"])
            y=target["class_labels"].numpy()
            annotated+=len(anns)
            images_with_positive+=bool((y==1).any())
            positive.update(target["original_labels"].tolist())
            crowd.update(target["crowd_labels"].tolist())
            labels.update((1+np.flatnonzero(y==1)).tolist())
            crowd_only.update((1+np.flatnonzero(y==0)).tolist())
        by_class = []
        for i,(name,tag,coco_name) in enumerate(MAPPING,1):
            by_class.append(dict(voc_index=i,voc=name,coco_index=tag,coco=coco_name,
                                 positive_images=labels[i],regular_instances=positive[i],crowd_instances=crowd[i],crowd_only_images=crowd_only[i]))
        return dict(n_images=len(self), images_with_mapped_regular_instance=images_with_positive,
                    images_without_mapped_regular_instance=len(self)-images_with_positive,
                    n_annotations=annotated, regular_mapped_instances=sum(positive.values()),
                    mapped_crowd_instances=sum(crowd.values()),by_class=by_class)
