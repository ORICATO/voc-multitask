"""Rebuild all-GT selective masks on CPU from the authenticated two-view A0/YOLO26l evidence."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ.get("VOC_PILOT", HERE.parent))
SELECTIVE = Path(os.environ.get("VOC_SELECTIVE", PILOT/"selective"))
sys.path[:0] = [str(SELECTIVE), str(PILOT)]
project = Path(os.environ.get("VOC_PROJECT", Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))
for path in (project/"基线（不包括权重）/_train", Path(os.environ.get("WSP_BASE_CODE", project)).parent/"_train"):
    if path.is_dir():
        sys.path.append(str(path))

import cache as selective_cache

TRAIN = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
SPLIT = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
A0 = "c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0"
YOLO = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
MASK_CODE = "56941c9df7eb5e7148ebceabf2c5cb86268c633613ac159e9981c47ec5d61182"
PARENT_FILES = {
    "A0_cache.jsonl.gz": "a2a705af496a9f78860e854e34c8e89d54e3aeaea3acaf95e836db9f102a957c",
    "A0_cache.json": "40ffa506cbe4a049b6e48e80603a830bf08a5318f65b8e5696ff0294f93fe056",
    "teacher_cache.jsonl.gz": "64383b27038fcf483f1b787c5774daf1bf3a5e5318dacfcc65df761f369eee8c",
    "teacher_cache.json": "a0473b46609b1d36e22b539ac598e82dc72b4738750bb9e51371ba8940c8f6ae",
}
VIEWS = ("original", "flip")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ids_sha(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def authenticated(prior, split):
    require(sha(split) == SPLIT, "Wrong archived split")
    parts = read(split)
    train, val = parts["train"], parts["validation"]
    require(len(train) == len(set(train)) == 1258 and len(val) == len(set(val)) == 315 and
            not set(train).intersection(val) and ids_sha(train) == TRAIN and ids_sha(val) == VAL,
            "Training/validation IDs overlap or differ from the original split")
    require(sha(selective_cache.__file__) == MASK_CODE, "Wrong implementation of the previous selective mask")
    for name, digest in PARENT_FILES.items():
        require(sha(prior/name) == digest, f"Source hash differs for {name}")
    mask, teacher = read(prior/"A0_cache.json"), read(prior/"teacher_cache.json")
    require(mask["ledger_sha256"] == PARENT_FILES["A0_cache.jsonl.gz"] and
            mask["source"] == dict(student_sha256=A0, teacher_cache_sha256=teacher["ledger_sha256"],
                                   ids_sha256=TRAIN, cache_code_sha256=MASK_CODE), "A0 source receipt mismatch")
    s = teacher["source"]
    require(teacher["ledger_sha256"] == PARENT_FILES["teacher_cache.jsonl.gz"] and teacher["qa"]["passed"] and
            s["teacher_sha256"] == s["weights_sha256"] == YOLO and s["ids_sha256"] == TRAIN and
            s["split_sha256"] == SPLIT and s["method"] == "official_coco80", "YOLO source receipt mismatch")
    return train, mask, teacher


def replay_old(old, teacher):
    """Recompute the original matcher, per-box IoUs, tiny/crowded geometry and both KD gates."""
    truth = old["student_gt"]
    sample = dict(image_id=old["id"], original_size=old["size"],
                  original_labels=torch.tensor(truth["labels"], dtype=torch.long, device="cpu"),
                  original_boxes=torch.tensor(truth["boxes"], dtype=torch.float32, device="cpu").reshape(-1,4))
    native = {}
    for view in VIEWS:
        points = [obj["points_by_view"][view] for obj in old["instances"]]
        require(all(type(n) is int and n >= 0 for n in points), f"Invalid 512 positive count for {old['id']}")
        native[view] = (old["student_views"][view], points)
    # This also checks the raw YOLO teacher matches and its original XML object order.
    replayed = selective_cache._annotation(sample, teacher, native)
    require(replayed == old, f"Could not exactly reproduce old A0 mask, raw views, positives or IoUs: {old['id']}")


def widen(row):
    instances = []
    for obj in row["instances"]:
        eligible, cls, box = {}, {}, {}
        for v in VIEWS:
            eligible[v] = obj["matches"][v] is not None and obj["points_by_view"][v] > 0
            missed = obj["student_matches"][v] is None
            cls[v] = eligible[v] and missed
            box[v] = eligible[v] and (missed or obj["teacher_iou"][v] >= obj["student_iou"][v]+selective_cache.MARGIN)
        if obj["tiny"] or obj["crowded"]:
            require((eligible, cls, box) == (obj["eligible_by_view"], obj["distill_cls"], obj["distill_box"]),
                    f"Original subset changed at {row['id']}/{obj['gt_index']}")
        instances.append({**obj, "target_group": True, "eligible": any(eligible.values()), "eligible_by_view": eligible,
                          "distill_cls": cls, "distill_box": box})
    return {**row, "instances": instances}


def group_stats(rows, accept):
    subset = [{"instances":[obj for obj in r["instances"] if accept(obj)]} for r in rows.values()]
    summary = selective_cache.summarize(subset)
    counts = dict(gt=0, teacher_hits=0, student_hits=0, target_with_points=0, eligible_gt=0,
                  distill_cls=0, distill_box=0, distill_any=0, images=0, images_distill_any=0)
    by_view = summary["by_view"]
    for v in VIEWS:
        by_view[v]["distill_any"] = 0
        by_view[v]["eligible_gt"] = 0
    for row in subset:
        objs = row["instances"]
        counts["images"] += bool(objs)
        counts["gt"] += len(objs)
        any_in_image = False
        for obj in objs:
            counts["teacher_hits"] += any(m is not None for m in obj["matches"].values())
            counts["student_hits"] += any(m is not None for m in obj["student_matches"].values())
            counts["target_with_points"] += any(obj["points_by_view"].values())
            counts["eligible_gt"] += any(obj["eligible_by_view"].values())
            cls, box = any(obj["distill_cls"].values()), any(obj["distill_box"].values())
            counts["distill_cls"] += cls
            counts["distill_box"] += box
            counts["distill_any"] += cls or box
            any_in_image |= cls or box
            for v in VIEWS:
                by_view[v]["eligible_gt"] += obj["eligible_by_view"][v]
                by_view[v]["distill_any"] += obj["distill_cls"][v] or obj["distill_box"][v]
        counts["images_distill_any"] += any_in_image
    return {"by_view": by_view, "unique": counts, "view_agreement": summary["target_view_agreement"]}


def statistics(rows):
    stats = selective_cache.summarize(rows)
    groups = {"all": lambda o: True, "tiny": lambda o: o["tiny"], "crowded": lambda o: o["crowded"],
              "tiny_or_crowded": lambda o: o["tiny"] or o["crowded"],
              "other": lambda o: not (o["tiny"] or o["crowded"]), "non_tiny": lambda o: not o["tiny"]}
    stats["groups"] = {name: group_stats(rows, accept) for name,accept in groups.items()}
    return stats


def verify_coverage(stats, old, teacher):
    keys = ("images","gt","target_gt","tiny_gt","crowded_gt","tiny_and_crowded_gt")
    require(tuple(stats[k] for k in keys) == (1258,2620,2620,237,634,79), "Invalid full-target GT coverage")
    groups = stats["groups"]
    require([groups[g]["unique"]["gt"] for g in ("all","tiny","crowded","tiny_or_crowded","other","non_tiny")]
            == [2620,237,634,792,1828,2383], "Incorrect diagnostic group denominators")
    for v in VIEWS:
        all_ = stats["by_view"][v]
        old_subset = groups["tiny_or_crowded"]["by_view"][v]
        require(all(old_subset[k] == val for k,val in old["stats"]["by_view"][v].items()),
                f"Old subset statistics changed ({v})")
        require(all_["teacher_hits"] == teacher["stats"]["by_view"][v]["teacher_hits"], "Teacher hit count changed")
        for k in ("target_gt","teacher_hits","student_hits","distill_cls","distill_box","distill_cls_points","distill_box_points"):
            require(all_[k] == old_subset[k]+groups["other"]["by_view"][v][k], f"Partition discrepancy in {v}/{k}")


def save_rows(path, rows):
    # A fixed gzip header yields the same ledger hash when generating or resuming the same experiment.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=4) as gz:
            for r in rows.values():
                gz.write((json.dumps(r, separators=(",", ":"), allow_nan=False)+"\n").encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_receipt(path, meta):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_or_build(prior, split, out):
    prior, split, out = map(Path,(prior,split,out))
    train, parent, teacher_meta = authenticated(prior, split)
    source = dict(ledger_sha256=parent["ledger_sha256"], teacher_cache_sha256=teacher_meta["ledger_sha256"],
                  teacher_sha256=YOLO, student_sha256=A0, split_sha256=SPLIT, ids_sha256=TRAIN,
                  validation_ids_sha256=VAL, prior_receipt_sha256=PARENT_FILES["A0_cache.json"],
                  teacher_receipt_sha256=PARENT_FILES["teacher_cache.json"], mask_code_sha256=MASK_CODE,
                  builder_sha256=sha(__file__))
    path, receipt = out/"A0_full_cache.jsonl.gz", out/"A0_full_cache.json"
    # Replaying the two authenticated source ledgers also checks unchanged views and logits
    # on resume. This is CPU-only and requires neither images nor a model checkpoint.
    rows, small_only = {}, {}
    old_iter = read_rows(prior/"A0_cache.jsonl.gz")
    teacher_iter = read_rows(prior/"teacher_cache.jsonl.gz")
    for iid, old, teacher in zip(train, old_iter, teacher_iter, strict=True):
        require(iid == old["id"] == teacher["id"], f"Wrong image order at {iid}")
        replay_old(old, teacher)
        small_only[iid] = {"instances":old["instances"]}
        rows[iid] = widen(old)
    require(selective_cache.summarize(small_only) == parent["stats"], "Prior selective totals differ")
    stats = statistics(rows)
    verify_coverage(stats, parent, teacher_meta)
    out.mkdir(parents=True, exist_ok=True)
    if path.is_file() and receipt.is_file():
        saved = read(receipt)
        if (saved.get("source")==source and saved.get("stats")==stats and saved.get("ledger_sha256")==sha(path)
                and all(a==b for a,b in zip(read_rows(path), rows.values(), strict=True))):
            return rows, saved
    save_rows(path, rows)
    meta = dict(source=source, ledger_sha256=sha(path), stats=stats, image_forwards=0,
                original_mask_replayed=True, method="all_GT_same_per_view_selective_gates",
                groups_note="tiny_or_crowded is the former target union. other is its complement. non_tiny includes crowded non-tiny GT.",
                unique_note="Each XML object counts once across the original and flipped views. Positive-point counts are per view.")
    save_receipt(receipt, meta)
    return rows, meta


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prior","split","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    a = cli.parse_args()
    _, meta = load_or_build(a.prior,a.split,a.out)
    print("FULL_CACHE_COMPLETE",meta["ledger_sha256"],meta["stats"]["groups"]["all"]["unique"],flush=True)
