"""Freeze the course IDs and a deterministic stratified subset for teacher development."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

import run_wsp as w
from voc_heads import VOC_CLASSES


def box_strata(ids):
    root = Path(w.DATA) / "trainval/trainval_annotations"
    flags = np.zeros((len(ids), 22), dtype=bool)
    instance_counts = np.zeros((len(ids), 2), dtype=np.int64)
    for i, identifier in enumerate(ids):
        xml = ET.parse(root / f"{identifier}.xml")
        objects = xml.findall("object")
        for obj in objects:
            flags[i, VOC_CLASSES.index(obj.findtext("name"))] = True
        boxes = np.asarray([
            [int(obj.findtext("bndbox/" + dim)) for dim in ("xmin","ymin","xmax","ymax")]
            for obj in objects
        ], dtype=float).reshape(-1,4)
        if not len(boxes):
            continue
        boxes[:, :2] -= 1
        areas = np.prod(boxes[:,2:] - boxes[:,:2], axis=1)
        image_area = int(xml.findtext("size/width")) * int(xml.findtext("size/height"))
        small = areas < image_area * .01
        intersections = np.prod(np.maximum(
            np.minimum(boxes[:,None,2:],boxes[None,:,2:])-
            np.maximum(boxes[:,None,:2],boxes[None,:,:2]),0),axis=-1)
        np.fill_diagonal(intersections, 0)
        crowded = intersections.max(axis=1) >= .5 * areas
        flags[i,20:] = [small.any(),crowded.any()]
        instance_counts[i] = [small.sum(),crowded.sum()]
    return flags, instance_counts


def prepare(cfg, dest):
    train, val = w.split_ids(w.DATA, cfg["seed"], cfg["train_ratio"])
    archived = (next(w.PROJECT.glob("*Cloud Studio*")) / "val_ids.txt").read_text().split()
    if val != archived or (len(train),len(val)) != (1258,315) or set(train) & set(val):
        raise ValueError("Course split differs from the verified split")
    flags, instances = box_strata(train)
    # Greedy multilabel stratification with seeded tie breaking and no validation inputs.
    rng = np.random.default_rng(42)
    remaining = np.ones(len(train), dtype=bool)
    selected = []
    target = flags.sum(0) * (200 / len(train))
    deficit = target.copy()
    weights = 1 / np.maximum(target, 1)
    for _ in range(200):
        delta = (2 * deficit - 1) * weights
        score = flags @ delta + rng.uniform(0, 1e-8, len(train))
        score[~remaining] = -np.inf
        i = int(score.argmax())
        remaining[i] = False
        selected.append(i)
        deficit -= flags[i]
    dev = sorted(selected)
    fit = np.flatnonzero(remaining).tolist()
    counts = {}
    for name, ix in (("teacher_train",fit),("teacher_dev",dev)):
        counts[name] = dict(zip([*VOC_CLASSES,"tiny_images","overlap_images"],flags[ix].sum(0).tolist()))
        counts[name].update(zip(["tiny_instances","overlap_instances"],instances[ix].sum(0).tolist()))
    record = {"seed":42,"train":train,"validation":val,
              "teacher_train":[train[i] for i in fit],"teacher_dev":[train[i] for i in dev],
              "strata":counts}
    if dest.exists() and json.loads(dest.read_bytes()) != record:
        raise ValueError("A previous experiment has a different split")
    w.save_json(dest,record)
    return record


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
