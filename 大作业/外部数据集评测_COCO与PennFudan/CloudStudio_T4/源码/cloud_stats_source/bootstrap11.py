"""Paired image-level bootstrap for the frozen external evaluation, on CPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CASES = ("edited_joint", "original_native", "original_joint")
METRICS = ("macro_F1", "mAP50", "mIoU", "mean")


def boxes(values):
    return np.asarray(values, dtype=np.float64).reshape(-1, 4)


def area(rectangles):
    return np.maximum(rectangles[..., 2:] - rectangles[..., :2], 0).prod(axis=-1)


def intersections(a, b):
    return np.maximum(
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]), 0,
    ).prod(axis=-1)


def match(box, scores, target, crowd):
    """Return one TP/FP record per unignored box in descending stable score order."""
    inter = intersections(box, target)
    iou = inter / np.maximum(area(box)[:, None] + area(target)[None, :] - inter, 1.e-9)
    crowd_cover = intersections(box, crowd) / np.maximum(area(box)[:, None], 1.e-9)
    used = np.zeros(len(target), dtype=bool)
    for k in np.argsort(-scores, kind="stable"):
        if len(target):
            nearest = np.argmax(iou[k])
            if iou[k, nearest] >= .5 and not used[nearest]:
                used[nearest] = True
                yield scores[k], 1
                continue
        if not (crowd_cover[k] >= .5).any():
            yield scores[k], 0


def ranks(records):
    # Inter-image tied scores retain input image order, as in the main scorer.
    records.sort(key=lambda triple: -triple[0])
    return (np.fromiter((r[1] for r in records), dtype=np.intp, count=len(records)),
            np.fromiter((r[2] for r in records), dtype=np.int8, count=len(records)))


def prepare(folder, pixels):
    report = json.loads((folder / "scores.json").read_bytes())
    ids = report["image_ids"]
    assert ids == sorted(set(ids)) and len(ids) == report["count"]
    by_id = {i: k for k, i in enumerate(ids)}
    with pixels.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        gt_pixels = {int(r[0]): np.asarray(r[1:-1], dtype=np.int64) for r in reader}
    n = len(ids)
    gt = np.zeros((n, 20), dtype=np.int32)
    cls = np.zeros((len(CASES), n, 2, 20), dtype=np.int32)
    seg = np.zeros((len(CASES), n, 2, 21), dtype=np.int64)
    records = [[[] for _ in range(20)] for _ in CASES]
    included = []
    seen = []
    digest = hashlib.sha256()
    with (folder / "predictions.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            i = row["id"]
            seen.append(i)
            if i not in by_id:
                continue
            included.append(i)
            k = by_id[i]
            true_cls = np.asarray(row["class_labels"])
            gt_labels = np.asarray(row["gt_class"], dtype=int)
            gt_boxes = boxes(row["gt_boxes"])
            crowd_labels = np.asarray(row["crowd_class"], dtype=int)
            crowd_boxes = boxes(row["crowd_boxes"])
            gt[k] = np.bincount(gt_labels, minlength=21)[1:]
            for case in (*CASES, "edited_native"):
                state, mode = case.split("_")
                head = row[state]
                result = head[mode]
                idx, values = result["cm"]
                cm = np.zeros(441, dtype=np.int64)
                cm[np.asarray(idx, dtype=np.intp)] = values
                cm = cm.reshape(21, 21)
                if not np.array_equal(gt_pixels[i], cm.sum(axis=1)):
                    raise ValueError(f"Annotation and prediction semantic pixel counts differ on {i} {case}")
                if case not in CASES:
                    continue
                j = CASES.index(case)
                present = np.asarray(result["cls"], dtype=bool)
                cls[j, k, 0] = 2 * (present & (true_cls == 1))
                cls[j, k, 1] = (present & (true_cls != 0)).astype(int) + (true_cls == 1)
                seg[j, k, 0] = cm.diagonal()
                seg[j, k, 1] = cm.sum(axis=1) + cm.sum(axis=0) - cm.diagonal()
                predicted_labels = np.asarray(head["box_class"], dtype=int)
                predicted_boxes = boxes(head["box"])
                scores = np.asarray(result["scores"], dtype=float)
                for c in np.unique(predicted_labels):
                    mask = predicted_labels == c
                    for score, hit in match(predicted_boxes[mask], scores[mask], gt_boxes[gt_labels == c], crowd_boxes[crowd_labels == c]):
                        records[j][c - 1].append((score, k, hit))
    assert included == ids and seen == sorted(ids + report["excluded_ids"])
    assert digest.hexdigest() == report["predictions_sha256"]
    return report, gt, cls, seg, [[ranks(rs) for rs in case] for case in records]


def weighted_ap(weights, gt, ranks_by_class):
    out = np.zeros(len(weights), dtype=float)
    for c, (images, hits) in enumerate(ranks_by_class):
        if not len(images):
            continue
        w = weights[:, images]
        tp = w * hits
        precision = np.cumsum(tp, axis=1) / np.maximum(1, np.cumsum(w, axis=1))
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        out += (envelope * tp).sum(axis=1) / np.maximum(gt[:, c], 1)
    return out / len(ranks_by_class)


def score(weights, gt, cls, seg, records):
    b, n = weights.shape
    weighted_gt = weights @ gt
    result = np.empty((b, len(CASES), len(METRICS)), dtype=float)
    for j in range(len(CASES)):
        sums = (weights @ cls[j].reshape(n, -1)).reshape(b, 2, 20)
        f1 = (sums[:, 0] / np.maximum(1, sums[:, 1])).mean(axis=-1)
        sums = (weights @ seg[j].reshape(n, -1)).reshape(b, 2, 21)
        iou_by_class = np.divide(sums[:, 0], sums[:, 1], where=sums[:, 1] > 0,
                                 out=np.full((b, 21), np.nan))
        iou = np.nanmean(iou_by_class, axis=-1)
        ap = weighted_ap(weights, weighted_gt, records[j])
        result[:, j] = 100 * np.column_stack((f1, ap, iou, (f1 + ap + iou) / 3))
    return result


def intervals(folder, seed, repeats, n, metrics, main_points, scorer, details):
    points = scorer(np.ones((1, n), dtype=np.int32))[0]
    np.testing.assert_allclose(points, main_points, rtol=0, atol=1e-8)
    rng = np.random.default_rng(seed)
    estimates = np.empty((repeats, len(CASES), len(metrics)), dtype=float)
    print("INDEPENDENT_POINT_CHECK", n, flush=True)
    for start in range(0, repeats, 12):
        stop = min(start + 12, repeats)
        draws = rng.integers(n, size=(stop - start, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in draws]).astype(np.int32)
        estimates[start:stop] = scorer(weights)
    paired = []
    for j in (1, 2):
        for k, m in enumerate(metrics):
            low, high = np.quantile(estimates[:, 0, k] - estimates[:, j, k], [.025, .975])
            paired.append(dict(comparison=f"{CASES[0]} minus {CASES[j]}", metric=m,
                               delta_points=points[0, k] - points[j, k], lower_95_points=low, upper_95_points=high))
    metadata = dict(unit="one paired image", n_images=n, replicates=repeats, seed=seed, numpy=np.__version__,
                    generator="numpy.default_rng.PCG64; N independent uniform integer draws with replacement each replicate",
                    interval="paired percentile 95% marginal; no multiplicity correction; percentage-point deltas",
                    ap="Recompute all-point AP on score-ranked TP/FP with integer bootstrap image weights. Stable ties use original image, detection, replicate order.",
                    points_verified_to=1.e-8, comparisons=paired, **details)
    (folder / "bootstrap.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    with (folder / "bootstrap.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=paired[0])
        writer.writeheader()
        writer.writerows(paired)
    print("BOOTSTRAP_COMPLETE", repeats, flush=True)


def bootstrap(folder, pixels, seed, repeats):
    report, *prepared = prepare(folder, pixels)
    n = report["count"]
    main_points = np.array([[report["scores"][case][m] for m in METRICS] for case in CASES])
    details = dict(dataset="COCO val2017 VOC20 projection", foreground_classes=20,
                   segmentation_classes_including_background=21, semantic_denominator_checks=n,
                   predictions_sha256=report["predictions_sha256"])
    intervals(folder, seed, repeats, n, METRICS, main_points, lambda w: score(w, *prepared), details)


def bootstrap_penn(folder, original, seed, repeats):
    from PIL import Image

    report = json.loads((folder / "scores.json").read_bytes())
    source = (folder / "predictions.jsonl").read_bytes()
    assert hashlib.sha256(source).hexdigest() == report["prediction_sha256"]
    rows = [json.loads(line) for line in source.splitlines()]
    names = [row["image"] for row in rows]
    assert names == sorted(set(names)) and len(rows) == report["images_tested"]
    assert names == json.loads((folder / "protocol.json").read_bytes())["ids"]
    n = len(rows)
    gt = np.array([[len(row["gt_boxes"])] for row in rows], dtype=np.int32)
    assert int(gt.sum()) == report["annotated_boxes"]
    totals = np.empty((len(CASES), n, 3), dtype=np.int64)
    records = [[] for _ in CASES]
    for k, row in enumerate(rows):
        with Image.open(original / "PedMasks" / (row["image"] + "_mask.png")) as mask:
            gt_pixels = np.count_nonzero(np.array(mask))
        assert gt_pixels == row["person_pixels"]
        for j, case in enumerate(CASES):
            entry = row[case]
            assert entry["union"] == gt_pixels + entry["predicted_pixels"] - entry["intersection"]
            totals[j, k] = entry["present"], entry["intersection"], entry["union"]
            for sc, hit in match(boxes(entry["boxes"]), np.array(entry["scores"]),
                                 boxes(row["gt_boxes"]), boxes([])):
                records[j].append((sc, k, hit))
    ordered = [[ranks(rs)] for rs in records]

    def scorer(w):
        output = np.empty((len(w), len(CASES), 3), dtype=float)
        for j in range(len(CASES)):
            hits, intersection, union = (w @ totals[j]).T
            ap = weighted_ap(w, w @ gt, ordered[j])
            output[:, j] = 100 * np.column_stack((hits / n, ap, intersection / union))
        return output

    metrics = ("image_recall_pct", "AP50_pct", "person_IoU_pct")
    points = np.array([[report["scores"][case][m] for m in metrics] for case in CASES])
    details = dict(dataset="Penn-Fudan Pedestrian", positive_class="person",
                   note="The image-level bootstrap conditions on these sampled images; location or sequence clustering is not modelled.",
                   semantic_denominator_checks=n, predictions_sha256=report["prediction_sha256"])
    intervals(folder, seed, repeats, n, metrics, points, scorer, details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "output")
    cli.add_argument("--pixels", type=Path, default=HERE / "target_pixels.csv")
    cli.add_argument("--seed", type=int, default=20261205)
    cli.add_argument("--replicates", type=int, default=1000)
    cli.add_argument("--penn", type=Path, help="Penn-Fudan original mask data directory; --out must point at its scores")
    args = cli.parse_args()
    if args.penn:
        bootstrap_penn(args.out, args.penn, args.seed, args.replicates)
    else:
        bootstrap(args.out, args.pixels, args.seed, args.replicates)
