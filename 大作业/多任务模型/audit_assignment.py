"""Reproduce the 512 × 512 FCOS training-split assignment counts from VOC XML."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import torch

from voc_heads.assignment import DEFAULT_BOUNDARIES, STRIDES, assign_points, make_points, valid_points
from voc_heads.geometry import ImageGeometry, VOC_CLASSES


PROJECT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT.parent / "VOCdataset"
DEFAULT_IDS = PROJECT.parent / "小组方案与划分" / "划分" / "train_ids.txt"


def audit(data_root, train_ids, boundaries=DEFAULT_BOUNDARIES):
    image_ids = train_ids.read_text(encoding="utf-8-sig").split()
    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError(f"Expected a non-empty ID list without duplicates: {train_ids}")
    annotation_dir = data_root / "trainval" / "trainval_annotations"
    canvas_size = (512, 512)
    points, strides = make_points([(512 // s, 512 // s) for s in STRIDES], "cpu")
    positives = [0] * len(STRIDES)
    total_boxes, covered_boxes = 0, 0
    missed = []

    for image_id in image_ids:
        xml = ElementTree.parse(annotation_dir / f"{image_id}.xml").getroot()
        original_size = tuple(int(xml.findtext(f"size/{k}")) for k in ("height", "width"))
        geo = ImageGeometry.letterbox(original_size, canvas_size)
        objects = xml.findall("object")
        classes = [obj.findtext("name") for obj in objects]
        labels = torch.tensor([VOC_CLASSES.index(name) + 1 for name in classes], dtype=torch.long)
        voc_boxes = [
            [int(obj.findtext(f"bndbox/{edge}")) for edge in ("xmin", "ymin", "xmax", "ymax")]
            for obj in objects
        ]
        boxes = geo.voc_boxes_to_canvas(torch.tensor(voc_boxes, dtype=torch.float32).reshape(-1, 4))
        matches, _ = assign_points(points, strides, valid_points(points, geo), boxes, labels, boundaries)
        positive = matches >= 0
        for i, stride in enumerate(STRIDES):
            positives[i] += int(((strides == stride) & positive).sum())
        covered = set(matches[positive].tolist())
        covered_boxes += len(covered)
        total_boxes += len(objects)
        for index, box in enumerate(voc_boxes):
            if index not in covered:
                missed.append({"image_id": image_id, "xml_index_0based": index,
                               "class": classes[index], "voc_box": box})

    return {
        "images": len(image_ids), "boxes": total_boxes, "covered_boxes": covered_boxes,
        "canvas_hw": list(canvas_size), "boundaries": list(boundaries),
        "positive_points_by_level": dict(zip(("P3", "P4", "P5", "P6", "P7"), positives)),
        "uncovered_boxes": missed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA, help="VOCdataset directory")
    parser.add_argument("--train-ids", type=Path, default=DEFAULT_IDS, help="Training image ID list")
    parser.add_argument("--boundaries", type=float, nargs=4, default=DEFAULT_BOUNDARIES,
                        metavar=("P3_MAX", "P4_MAX", "P5_MAX", "P6_MAX"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.data_root, args.train_ids, args.boundaries), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
