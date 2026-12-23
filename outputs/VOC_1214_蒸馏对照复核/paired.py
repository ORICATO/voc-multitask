"""Paired image bootstrap of the original three-fold, equal-weight native scores."""
from pathlib import Path
import os
import csv
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "2"
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CACHE = PROJECT / "tmp/voc1214_kd_verification"
REF = PROJECT / "最新模型_VOC_1214/模型与对照/VOC_1214"
os.environ["VOC_DATA"] = str(PROJECT / "最新模型_VOC_1214/复现数据/VOCdataset")
sys.path.insert(0, str(REF / "src"))
from protocol import read, sha, split
from metrics import report, match

METRICS = ["F1", "AP50", "AP75", "mIoU", "mean"]
LABELS = ["Macro-F1", "mAP50", "mAP75", "mIoU", "三项均值"]
DRAWS = 10000
SEED = 20261217


def ap_samples(weights, gt, det):
    """Reuse per-image matches. At each hit, recompute its global rank under image weights."""
    counts = np.stack([np.bincount(c, minlength=20) for _, c in gt])
    total = weights @ counts
    image = np.repeat(np.arange(len(gt)), [len(x) for x in det])
    raw = np.concatenate(det)
    order = np.argsort(-raw[:, 5], kind="stable")
    hits = [np.concatenate([match(p, g, t) >= 0 for p, g in zip(det, gt, strict=True)])
            for t in (0.50, 0.75)]
    out = np.zeros((len(weights), 2))
    for k in range(20):
        idx = order[raw[order, 4] == k]
        # Counts per image up to each confidence rank. With duplicate images,
        # the last of consecutive correct copies maximizes precision in that block.
        by_img = np.zeros((len(idx), len(gt)), dtype=np.int32)
        by_img[np.arange(len(idx)), image[idx]] = 1
        np.cumsum(by_img, axis=0, out=by_img)
        for t, ok in enumerate(hits):
            found = ok[idx]
            if not found.any():
                continue
            ranks = weights @ by_img[found].T
            copies = weights[:, image[idx[found]]]
            precision = copies.cumsum(1) / ranks.clip(min=1)
            precision[copies == 0] = 0
            envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            out[:, t] += (envelope * copies).sum(1) / total[:, k].clip(min=1)
    return out / 20


def samples(data, weights):
    y, p, mats = data["y"], data["pred"], data["mats"]
    det = np.split(data["det"], np.cumsum(data["lengths"])[:-1])
    offsets = np.cumsum(data["counts"])[:-1]
    gt = list(zip(np.split(data["boxes"], offsets), np.split(data["classes"], offsets), strict=True))
    pos, pred = y > 0, p & (y != 0)
    tp = weights @ (pos & pred)
    denom = weights @ (pos.astype(int) + pred)
    f1 = (2 * tp / denom.clip(min=1)).mean(1)
    diag = np.diagonal(mats, axis1=1, axis2=2)
    union = weights @ (mats.sum(1) + mats.sum(2) - diag)
    iou = np.nanmean((weights @ diag) / np.where(union > 0, union, np.nan), axis=1)
    ap50, ap75 = ap_samples(weights, gt, det).T
    result = np.stack([f1, ap50, ap75, iou, (f1 + ap50 + iou) / 3], 1)
    # Check unweighted and resampled rows against literal duplicated images.
    for j in (0, 1, 2, 101, DRAWS):
        ii = np.repeat(np.arange(len(y)), weights[j].astype(int))
        expected = report(y[ii], p[ii], [gt[k] for k in ii], [det[k] for k in ii], mats[ii])
        np.testing.assert_allclose(result[j], [expected[k] for k in METRICS], rtol=0, atol=1e-12)
    return result * 100


def main():
    replay = read(HERE / "replay.json")
    rng = np.random.default_rng(SEED)
    values = []
    sizes = []
    for fold in range(3):
        _, ids = split(fold)
        n = len(ids)
        sizes.append(n)
        weights = np.vstack([np.ones(n), rng.multinomial(n, [1/n] * n, size=DRAWS)])
        fold_vals = []
        for letter in "AD":
            run = f"{letter}{fold}"
            path = CACHE / (run + ".npz")
            assert sha(path) == replay[run]["arrays_sha256"]
            with np.load(path, allow_pickle=False) as f:
                data = dict(f)
            assert data["ids"].tolist() == ids
            if letter == "A":
                truth = {k: data[k] for k in ("boxes", "classes", "counts", "y")}
            else:
                for k, expected in truth.items():
                    np.testing.assert_array_equal(data[k], expected)
            result = samples(data, weights)
            expected = [100 * replay[run]["scores"][k] for k in METRICS]
            np.testing.assert_allclose(result[0], expected, rtol=0, atol=1e-10)
            assert max(map(abs, replay[run]["diff_from_archive"].values())) < 1e-10
            fold_vals.append(result)
            print(run, "verified", result[0].round(5), flush=True)
        values.append(np.stack(fold_vals))

    # Each fold has its own draws. Pair within fold and average the three
    # differences at each replicate, never pool scores across models.
    values = np.stack(values)
    rows = []
    for i, (a, d) in enumerate([*values, values.mean(0)]):
        diff = d - a
        ci = np.quantile(diff[1:], [0.025, 0.975], axis=0)
        print(i, "D-A", diff[0].round(4), "95% bounds", ci.round(4), flush=True)
        for j, metric in enumerate(LABELS):
            rows.append([f"A{i}/D{i}" if i < 3 else "三折等权平均",
                         sizes[i] if i < 3 else sum(sizes), metric,
                         f"{a[0,j]:.4f}", f"{d[0,j]:.4f}", f"{diff[0,j]:+.4f}",
                         f"{ci[0,j]:+.4f}", f"{ci[1,j]:+.4f}", DRAWS, SEED])
    with (HERE / "蒸馏复评与配对区间.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["开发折", "留出图数", "指标", "无蒸馏（%）", "有蒸馏（%）",
                         "有减无（百分点）", "95%下限（百分点）", "95%上限（百分点）",
                         "重采样次数", "重采样种子"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
