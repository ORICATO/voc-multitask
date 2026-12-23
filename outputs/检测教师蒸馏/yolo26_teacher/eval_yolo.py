"""Score the fixed 315 course images with a 20-class YOLO26 teacher and archived comparators."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

PILOT = Path(os.environ.get("VOC_PILOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(PILOT))
from compare_val315 import require, same_gt, subset_flags
from eval_full import metrics
from audit_pilot import false_positive_pairs

CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
TRAIN_SHA = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
PRIOR_SHA = "862889a2cb549f90f6a0f33b1ee3736614d08f2eaa74847f360e7e1781ba1181"
TRUTH_SHA = "fb76d840710462fe64f8dfdb87e2266bd650efd2c6940fce51521f93a51ec996"
RAW_JOINT_SHA = "c06718410c5b55a450a400ab00afe4c45f2931347cad15b3e8cb5feb3d3d5d91"
NEW = "yolo26"
CONFIG = dict(imgsz=832, conf=.05, iou=.60, max_det=100, end2end=False,
              rect=False, agnostic_nms=False, augment=False, half=False)
REFS = ("epoch18", "old_teacher", "raw_epoch21", "A0_native", "A0_joint")
LABEL = dict(yolo26="YOLO26 检测教师（832）", epoch18="全量 FCOS 教师第 18 轮（640）",
             old_teacher="1,058 张训练的 FCOS 教师第 18 轮（640）", raw_epoch21="原始多任务第 21 轮原生检测（512）",
             raw_joint="原始多任务第 21 轮联合检测（512）",
             A0_native="A0 原生检测（512）", A0_joint="A0 联合检测（512）",
             A0_truth_native="A0 纯真值训练后原生检测（512）", A0_truth_joint="A0 纯真值训练后联合检测（512）")
# AP50, TP, FP, tiny hits and crowded hits from the authenticated FCOS and selective-run summaries.
EXPECTED = {
    "epoch18": (74.0065260820808, 437, 83, 12, 68), "old_teacher": (70.1478114217613, 411, 108, 10, 59),
    "raw_epoch21": (78.8400395307737, 480, 109, 13, 79), "raw_joint": (80.0100614243348, 475, 76, 12, 77),
    "A0_native": (79.1022074621567, 481, 111, 13, 79), "A0_joint": (80.3248260806155, 479, 82, 12, 79),
    "A0_truth_native": (79.8077944778509, 494, 115, 13, 81), "A0_truth_joint": (80.73925259161, 487, 92, 11, 81),
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def id_hash(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def read_rows(path, ids, expected_hash):
    require(sha(path) == expected_hash, f"Archived ledger SHA mismatch: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    require([r["id"] for r in rows] == ids, f"Incorrect validation IDs or order in {path}")
    return rows


def reference(split, prior, truth, raw_joint=None):
    parts = json.loads(split.read_bytes())
    train, ids = parts["train"], parts["validation"]
    require(len(set(ids)) == 315 and len(set(train)) == 1258 and not set(train).intersection(ids)
            and id_hash(train) == TRAIN_SHA and id_hash(ids) == VAL_SHA, "Wrong course split or order")
    rows = read_rows(prior, ids, PRIOR_SHA)
    for r in rows:
        require(same_gt(r["gt"], r["teacher_gt"]), f"Historical GT geometries differ on {r['id']}")
        r["predictions"] = {k: r["predictions"][k] for k in REFS}
    names = list(REFS)
    if raw_joint:
        for r, s in zip(rows, read_rows(raw_joint, ids, RAW_JOINT_SHA)):
            require(r["size"] == s["size"] and same_gt(r["gt"], s["gt"]), f"Raw joint GT mismatch on {r['id']}")
            r["predictions"]["raw_joint"] = s["pred"]
        names.append("raw_joint")
    if truth:
        for r, s in zip(rows, read_rows(truth, ids, TRUTH_SHA)):
            require(r["size"] == s["size"] and same_gt(r["gt"], s["gt"]), f"A0_truth GT mismatch on {r['id']}")
            require(len(s["pred"]["boxes"]) == len(s["native_scores"]), "A0 truth candidate count mismatch")
            r["predictions"]["A0_truth_native"] = {**s["pred"], "scores": s["native_scores"]}
            r["predictions"]["A0_truth_joint"] = s["pred"]
        names.extend(("A0_truth_native", "A0_truth_joint"))
    return rows, names


def image_paths(data, ids):
    data = data.resolve()
    if data.is_file() and data.suffix.lower() in (".yaml", ".yml"):
        import yaml
        cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
        declared = cfg["names"]
        names = [declared[i] for i in range(len(declared))]
        require(names == CLASSES, "Dataset YAML class order differs from VOC")
        base = data.parent / cfg.get("path", ".")
        val = base / cfg["val"]
        if val.is_file():
            images = [base / p for p in val.read_text(encoding="utf-8-sig").splitlines() if p.strip()]
            require([p.stem for p in images] == ids, "YAML val list differs from fixed 315 images")
            return images, None
        require(val.is_dir(), f"Validation image directory not found: {val}")
        return [val / (i + ".jpg") for i in ids], None
    for prefix in (data / "trainval", data, data / "VOCdataset" / "trainval"):
        if (prefix / "trainval_images").is_dir():
            return [prefix / "trainval_images" / (i + ".jpg") for i in ids], prefix / "trainval_annotations"
    prepared = data / "images" / "validation"
    require(prepared.is_dir(), f"Expected a VOCdataset, prepared YOLO directory, or final.yaml at {data}")
    return [prepared / (i + ".jpg") for i in ids], None


def image_gt(image, annotations, size):
    with Image.open(image) as im:
        require(im.size == tuple(reversed(size)), f"JPEG dimensions disagree with archived GT: {image}")
    if annotations:
        root = ET.parse(annotations / (image.stem + ".xml"))
        labels, boxes = [], []
        for obj in root.findall("object"):
            coords = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            labels.append(CLASSES.index(obj.findtext("name")) + 1)
            boxes.append([coords[0] - 1, coords[1] - 1, coords[2], coords[3]])
    else:
        label_file = image.parents[2] / "labels" / image.parent.name / (image.stem + ".txt")
        labels, boxes = [], []
        h, w = size
        for line in label_file.read_text(encoding="utf-8-sig").splitlines():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = map(float, (x, y, bw, bh))
            labels.append(int(c) + 1)
            boxes.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
    return {"labels": labels, "boxes": boxes}


def metric_module(path):
    project = Path(os.environ.get("VOC_PROJECT", Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"))
    wsp = Path(os.environ.get("WSP_BASE_CODE", project))
    candidates = [path] if path else [project / "基线（不包括权重）/_train/metrics.py", wsp.parent / "_train/metrics.py"]
    source = next((p for p in candidates if p.is_file()), None)
    require(source is not None, "Course metrics.py missing. Supply --metric-code <_train/metrics.py>.")
    spec = importlib.util.spec_from_file_location("course_detection_metrics", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recording_predictor():
    from ultralytics.models.yolo.detect import DetectionPredictor
    import torch

    class RecordingPredictor(DetectionPredictor):
        # 8.4.30 exposes the NMS candidate indices to its optional feature exporter.
        # Keep the native NMS, box rescaling and Results construction unchanged.
        @staticmethod
        def get_obj_feats(feat_maps, idxs):
            return idxs

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            dense = preds[0] if isinstance(preds, (tuple, list)) else preds
            require(not self.model.end2end and tuple(img.shape[2:]) == (832, 832)
                    and dense.dtype == torch.float32 and dense.ndim == 3 and dense.shape[1] == 24,
                    "Expected the FP32 one-to-many YOLO26 head before classwise NMS")
            self._feats = True
            results = super().postprocess(preds, img, orig_imgs, **kwargs)
            for i, result in enumerate(results):
                idxs = result.feats.reshape(-1).long()
                probs = dense[i, 4:].T[idxs]
                b = result.boxes
                require(len(b) == len(idxs) and len(b) <= self.args.max_det and
                        (len(b) > 0 or not bool((dense[i, 4:] > self.args.conf).any())),
                        "A YOLO NMS batch ended before all images were processed")
                if len(b):
                    score, cls = probs.max(1)
                    require(torch.equal(score, b.conf) and torch.equal(cls, b.cls.long()) and
                            bool(torch.isfinite(probs).all()) and bool(((probs >= 0) & (probs <= 1)).all()),
                            "Retained box and originating class probabilities disagree")
                result.course_probs = probs.cpu().tolist()
                result.course_indices = idxs.cpu().tolist()
            return results

    return RecordingPredictor


def forward(weights, paths, rows, batch, device):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread

    require(ultralytics.__version__ == "8.4.30", "Install the experiment's ultralytics==8.4.30")
    require(weights.is_file() and weights.suffix == ".pt", f"Missing fine-tuned PyTorch checkpoint: {weights}")
    model = YOLO(str(weights), task="detect")
    names = [model.names[i] for i in range(len(model.names))]
    head = model.model.model[-1]
    require(names == CLASSES and hasattr(head, "one2one_cv3") and head.nc == 20
            and head.reg_max == 1, "Expected dual-head, fine-tuned YOLO26 Detect with 20 VOC classes")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = recording_predictor()
    for start in range(0, len(paths), batch):
        inputs = []
        for path in paths[start:start + batch]:
            # Match Ultralytics' file loader and the pilot's OpenCV JPEG decoder.
            # Named frames preserve the fixed order and IDs through the batched predictor.
            bgr = imread(str(path))
            require(bgr is not None, f"Could not decode validation JPEG: {path}")
            frame = Image.fromarray(bgr[..., ::-1])
            frame.filename = str(path)
            inputs.append(frame)
        results = model.predict(source=inputs, predictor=predictor,
                                device=device, batch=batch, verbose=False, save=False, **CONFIG)
        require(len(results) == len(inputs), "YOLO skipped images")
        for r, p in zip(rows[start:start + batch], results):
            require(Path(p.path).stem == r["id"] and list(p.orig_shape) == r["size"], "Prediction IDs or shapes mismatch")
            b = p.boxes.cpu()
            boxes = b.xyxy.numpy()
            require(np.isfinite(boxes).all() and (boxes[:, 2:] >= boxes[:, :2]).all(), "Invalid output boxes")
            r["predictions"][NEW] = dict(boxes=boxes.tolist(), labels=(b.cls.int()+1).tolist(), scores=b.conf.tolist())
            r["class_probabilities"] = p.course_probs
            r["source_candidate_indices"] = p.course_indices
        if start % (10 * batch) == 0:
            print(f"YOLO26_VALIDATION {min(start+batch,len(paths))}/{len(paths)}", flush=True)
    train_args = (model.ckpt or {}).get("train_args") or {}
    return dict(ultralytics=ultralytics.__version__, torch=str(torch.__version__),
                device=str(model.predictor.device), batch=batch, jpeg_decoder="Ultralytics OpenCV imread",
                params_count=sum(p.numel() for p in model.model.parameters()),
                checkpoint_training_args={k: train_args.get(k) for k in ("model", "data", "imgsz", "epochs", "seed")})


def pair(rows, matches, models, names):
    paired = {n: {g: {"gained": 0, "lost": 0, "both_hit": 0, "both_missed": 0}
                  for g in ("all", "tiny", "crowded")} for n in names}
    events = []
    for n in names:
        paired[n]["fp"] = dict(added=0, removed=0, retained=0)
    for i, r in enumerate(rows):
        tiny, crowded = subset_flags(r["gt"]["boxes"], r["size"])
        preds = r["predictions"]
        for j, c in enumerate(r["gt"]["labels"]):
            row = dict(image_id=r["id"], gt_index=j, label=c, class_name=CLASSES[c-1],
                       bbox_xyxy=json.dumps(r["gt"]["boxes"][j]), tiny=int(tiny[j]), crowded=int(crowded[j]))
            for n in [NEW, *names]:
                k = matches[n][i].get(j)
                row[n + "_hit"] = int(k is not None)
                row[n + "_pred_index"] = k
                row[n + "_score"] = preds[n]["scores"][k] if k is not None else None
            for n in names:
                status = (("both_missed", "gained"), ("lost", "both_hit"))[row[n+"_hit"]][row[NEW+"_hit"]]
                for g, keep in (("all", True), ("tiny", tiny[j]), ("crowded", crowded[j])):
                    if keep:
                        paired[n][g][status] += 1
            events.append(row)
        fps = {}
        for n in [NEW, *names]:
            used = set(matches[n][i].values())
            fps[n] = [k for k, s in enumerate(preds[n]["scores"]) if s >= .5 and k not in used]
        for n in names:
            keep, new, old = false_positive_pairs(preds[n], preds[NEW], fps[n], fps[NEW])
            totals = paired[n]["fp"]
            for key, values in (("retained", keep), ("added", new), ("removed", old)):
                totals[key] += len(values)
    for n, data in paired.items():
        for g in ("all", "tiny", "crowded"):
            d = data[g]
            require(sum(d.values()) == models[NEW][g+"_total"] and
                    d["gained"] + d["both_hit"] == models[NEW][g+"_hits"] and
                    d["lost"] + d["both_hit"] == models[n][g+"_hits"], "GT pair counts fail reconciliation")
        d = data["fp"]
        require(d["added"]+d["retained"] == models[NEW]["FP"] and d["removed"]+d["retained"] == models[n]["FP"],
                "False-positive pair counts fail reconciliation")
        data["delta_map50_pp"] = models[NEW]["map50"] - models[n]["map50"]
    return paired, events


def report(out, s):
    lines = ["# YOLO26 教师的 315 张固定验证图检测结果", "",
             "所有模型按课程 20 类全点插值 AP50 复算。YOLO26 使用 832 方形输入、原图单次前向、FP32 和逐类 NMS（IoU 0.60）。"
             "在 Ultralytics 8.4.30 中显式选用 one-to-many 检测头。保留置信度大于 0.05 的候选，每图最多 100 框。", "",
             "同类框分数至少 0.50、与真值 IoU 至少 0.50 时记为命中。极小框面积小于图像面积 1%，"
             "重叠框与另一真值框的相交面积至少占自身的 50%。所有模型依照归档顺序匹配每张图上的全部真值框。", "",
             "| 模型 | AP50（%） | 命中／676 | 极小／53 | 重叠／164 | 误报 | 漏报 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in s["models"].items():
        lines.append(f"| {LABEL[n]} | {m['map50']:.4f} | {m['TP']} | {m['tiny_hits']} | {m['crowded_hits']} | {m['FP']} | {m['FN']} |")
    lines.extend(["", "## YOLO26 在同一实例上的双向变化", "",
                  "| 参照 | AP50 差（百分点） | 全部找回／丢失 | 极小找回／丢失 | 重叠找回／丢失 | 误报新增／消除 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for n, p in s["paired_yolo_vs"].items():
        values = [LABEL[n], f"{p['delta_map50_pp']:+.4f}", *[f"{p[g]['gained']}／{p[g]['lost']}" for g in ("all", "tiny", "crowded")],
                  f"{p['fp']['added']}／{p['fp']['removed']}"]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", s["truth_comparison"], "",
                  "逐实例 CSV 列出图像 ID、真值框索引、类别及各模型匹配得分。逐图账本保留 YOLO26 每个检测框对应的真实 20 维类别概率，按 VOC 前景类别顺序排列。"])
    out.write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(a):
    raw_joint = a.raw_joint_ledger
    if raw_joint is None and a.truth_ledger and a.truth_ledger.with_name("raw_base.jsonl.gz").is_file():
        raw_joint = a.truth_ledger.with_name("raw_base.jsonl.gz")
    rows, names = reference(a.split, a.prior_ledger, a.truth_ledger, raw_joint)
    ids = [r["id"] for r in rows]
    paths, annotations = image_paths(a.data, ids)
    for r, image in zip(rows, paths):
        require(same_gt(r["gt"], image_gt(image, annotations, r["size"])), f"Input annotations differ from course GT in {r['id']}")
    course = metric_module(a.metric_code)
    runtime = forward(a.weights, paths, rows, a.batch, a.device)
    models, matches = {}, {}
    for n in [NEW, *names]:
        models[n], matches[n] = metrics(course, rows, n, n, CLASSES)
        require([models[n][g+"_total"] for g in ("all", "tiny", "crowded")] == [676, 53, 164], f"Wrong GT coverage: {n}")
        if n in EXPECTED:
            ap, *fixed = EXPECTED[n]
            require(abs(models[n]["map50"]-ap) < 1e-8 and
                    [models[n][k] for k in ("TP", "FP", "tiny_hits", "crowded_hits")] == fixed,
                    f"{n} failed to reproduce the archived detection scores")
    paired, events = pair(rows, matches, models, names)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "yolo26_teacher.jsonl.gz"
    tmp = ledger.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as f:
        for r in rows:
            compact = {k: r[k] for k in ("id", "size", "gt", "source_candidate_indices", "class_probabilities")}
            compact["pred"] = r["predictions"][NEW]
            f.write(json.dumps(compact, separators=(",", ":"), allow_nan=False)+"\n")
    tmp.replace(ledger)
    instances = out / "yolo26_teacher_instances.csv"
    tmp = instances.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=events[0].keys())
        writer.writeheader()
        writer.writerows(events)
    tmp.replace(instances)
    summary = dict(images=len(ids), instance_count=len(events), validation_ids=ids, ids_sha256=VAL_SHA,
                   train_ids_sha256=TRAIN_SHA, classes=CLASSES, protocol=CONFIG, runtime=runtime,
                   truth_comparison=("已复算 A0 纯真值训练后的原生和联合检测。" if a.truth_ledger else
                                     "本次未提供 A0_truth 逐图账本，无法复算其原生和联合检测的配对变化。"),
                   checkpoint=str(a.weights), metrics_source=str(course.__file__),
                   hashes=dict(weights=sha(a.weights), split=sha(a.split), course_metrics=sha(course.__file__),
                               prior=PRIOR_SHA, truth=TRUTH_SHA if a.truth_ledger else None,
                               raw_joint=RAW_JOINT_SHA if raw_joint else None,
                               ledger=sha(ledger), instances_csv=sha(instances)),
                   models=models, paired_yolo_vs=paired)
    report(out / "YOLO26教师检测对照.md", summary)
    dest = out / "yolo26_teacher_summary.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(dest)
    print("YOLO26_EVAL_COMPLETE", dest, models[NEW]["map50"], flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "split", "data", "prior-ledger", "output"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--truth-ledger", type=Path)
    cli.add_argument("--raw-joint-ledger", type=Path, help="Optional raw_base.jsonl.gz; auto-detected beside --truth-ledger")
    cli.add_argument("--metric-code", type=Path, help="Original course _train/metrics.py")
    cli.add_argument("--device", default="0")
    cli.add_argument("--batch", type=int, default=4)
    args = cli.parse_args()
    if args.batch < 1:
        cli.error("--batch must be positive")
    run(args)
