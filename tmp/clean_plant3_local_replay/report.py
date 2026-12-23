"""Verify the frozen clean-plant comparison and render its Chinese report."""
import argparse
import csv
import json
import math
import os
import struct
from pathlib import Path
from urllib.parse import quote


NAMES = {"baseline": "原模型", "fixed": "固定规则编辑", "llm": "语言模型编辑",
         "threshold": "盆栽分类阈值", "fusion": "FCOS 检测补正"}
CHANGE_KEYS = ("fixed_fn", "new_fp", "lost_tp", "fixed_fp")
CHANGE_NAMES = ("找回漏报", "新增误报", "新增漏报", "消除误报")


def _read(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def _require(test, message):
    if not test:
        raise ValueError(message)


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _same_metric(x, y, field):
    if x is None or y is None:
        _require(x is y, field)
    else:
        _require(math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-7), f"{field}: {x} != {y}")


def _verify(out, split, selection, final):
    methods = final["methods"]
    _require(set(("baseline", "threshold", "fusion")) <= set(methods) <= set(NAMES), "method families")
    dev, hold, train = (split[k] for k in ("dev", "hold", "train_calibration"))
    joined = [*dev, *hold, *train]
    _require(len(joined) == len(set(joined)), "split IDs overlap or repeat")
    _require(final["adopt"] == selection["adopt"] and final["stage"] == selection["stage"], "selection lock")
    raw, decisions = {}, {}
    for k in NAMES:
        if k not in methods:
            continue
        method = methods[k]
        source = _read(out / f"hold_{k}.json")
        if isinstance(source, dict) and "rows" in source:
            source = source["rows"]
        if k in ("threshold", "fusion") and isinstance(source, (dict, str)):
            ref = source.get("source", source.get("ref")) if isinstance(source, dict) else source
            _require(ref in ("baseline", "hold_baseline.json"), f"{k} raw source")
            source = raw["baseline"]
        _require(isinstance(source, list) and [r["id"] for r in source] == hold, f"{k} hold IDs/order")
        raw[k] = source
        t = method["threshold"]
        d = method["detection"]
        if k in selection["choices"]:
            choice = selection["choices"][k]
            _require(all(choice[key] == method[key] for key in ("name", "threshold", "detection")), f"{k} selection")
        tp, fp, fn = [0]*20, [0]*20, [0]*20
        tn = small_tp = small_n = ignored = 0
        decisions[k] = []
        for i, row in enumerate(source):
            probs, labels = row["probs"], row["labels"]
            _require(len(probs) == len(labels) == 20 and all(v in (-1, 0, 1) for v in labels), f"{k} labels")
            _require(all(0 <= v <= 1 for v in [*probs, row["det"]]), f"{k} probabilities")
            _require(row["prob"] == probs[15] and row["label"] == labels[15], f"{k} pottedplant index")
            _require(not row["small"] or row["label"] == 1, f"{k} small label")
            if k != "baseline":
                base = raw["baseline"][i]
                _require(labels == base["labels"] and row["small"] == base["small"], f"{k} changed ground truth")
                if k in ("threshold", "fusion"):
                    _require(probs == base["probs"] and row["det"] == base["det"], f"{k} changed raw prediction")
            for c, (prob, y) in enumerate(zip(probs, labels)):
                decision = _f32(prob) >= _f32(t if c == 15 else 0.5)
                if c == 15:
                    decision |= d is not None and _f32(row["det"]) >= _f32(d)
                    decisions[k].append(decision)
                    tn += int(y == -1 and not decision)
                    ignored += int(y == 0)
                    small_n += int(row["small"])
                    small_tp += int(row["small"] and decision)
                tp[c] += int(y == 1 and decision)
                fp[c] += int(y == -1 and decision)
                fn[c] += int(y == 1 and not decision)
        p = 15
        f1s = [2*a/max(1,2*a+b+c) for a,b,c in zip(tp,fp,fn)]
        check = {"n": len(hold), "tp": tp[p], "fp": fp[p], "fn": fn[p], "tn": tn, "ignored": ignored,
                 "small_tp": small_tp, "small_n": small_n, "small_fn": small_n-small_tp,
                 "small_recall": small_tp/small_n if small_n else None, "f1": f1s[p],
                 "precision": tp[p]/max(1,tp[p]+fp[p]), "recall": tp[p]/max(1,tp[p]+fn[p]),
                 "macro_f1": sum(f1s)/20}
        plant, tasks = method["plant"], method["tasks"]
        for field, value in check.items():
            _same_metric(plant[field], value, f"{k} {field}")
        _require(plant["decisions"] == decisions[k], f"{k} saved decisions")
        _same_metric(tasks["f1"], check["macro_f1"], f"{k} three-task F1")
        _same_metric(tasks["mean"], (tasks["f1"]+tasks["mAP50"]+tasks["mIoU"])/3, f"{k} task mean")
        prediction_family = "baseline" if k in ("threshold","fusion") else k
        summary_path = out / f"hold_{prediction_family}_tasks.json"
        if summary_path.is_file():
            saved_tasks = _read(summary_path)
            _require(saved_tasks["n"] == len(hold), f"{k} detector/segmenter sample count")
            for field in ("mAP50", "mIoU"):
                _same_metric(saved_tasks[field], tasks[field], f"{k} saved {field}")
            if k == prediction_family:
                _same_metric(saved_tasks["f1"], tasks["f1"], f"{k} saved macro F1")
        if k in ("threshold", "fusion"):
            for key in ("mAP50", "mIoU"):
                _same_metric(tasks[key], methods["baseline"]["tasks"][key], f"{k} {key}")
        changes = {key: [] for key in CHANGE_KEYS}
        for row, b, m in zip(source, decisions["baseline"], decisions[k]):
            y = row["label"]
            if y == 0 or b == m:
                continue
            key = ("fixed_fn" if m else "lost_tp") if y == 1 else ("new_fp" if m else "fixed_fp")
            changes[key].append(row["id"])
        for key, values in changes.items():
            _require(sorted(method["changes"][key]) == sorted(values), f"{k} {key} image IDs")
    return raw, decisions


def _original(iid, project):
    path = Path("VOCdataset", "trainval", "trainval_images", f"{iid}.jpg")
    return (Path(project) / path).resolve() if project else path


def _url(path, out):
    try:
        return quote(Path(os.path.relpath(path, out)).as_posix(), safe="/.-_")
    except ValueError:  # The image and report are on different Windows drives.
        return path.resolve().as_uri()


def _csv(out, project, raw, decisions):
    headings = ["图像ID", "原图路径", "盆栽标签", "小目标正例", "最大盆栽框面积占比"]
    for k in raw:
        headings += [NAMES[k] + s for s in ("分类概率", "检测最高分", "最终判定", "结果")]
    with (out / "逐图对照.csv").open("w", newline="", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(headings)
        for i, base in enumerate(raw["baseline"]):
            y = base["label"]
            cells = [base["id"], str(_original(base["id"], project)), y, int(base["small"]), base.get("max_gt_area_fraction")]
            for k, rows in raw.items():
                pred = decisions[k][i]
                result = "困难标签" if y == 0 else (("TP" if pred else "FN") if y == 1 else ("FP" if pred else "TN"))
                cells.extend([rows[i]["prob"], rows[i]["det"], int(pred), result])
            w.writerow(cells)


def _number(x):
    return "—" if x is None else f"{x:.4f}"


def _table(lines, headers, rows):
    lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    lines.append("")


def _diagnosis(lines, out, selection):
    diag = _read(out / "diagnostic" / "diagnosis.json")
    _require(diag["stage"] == selection["stage"], "diagnostic stage differs from selection")
    lines += ["## 开发集漏报诊断", "",
              f"原模型漏掉 {diag['fn']} 张正例。把 C5 每个位置投影到盆栽分类器后，"
              f"按有效图像区域加权平均，重建图像级 logit 的最大绝对误差为 {diag['max_reconstruction_error']:.3g}。"
              f"在 {diag['positive_inside_fn']} 张漏报图上，盆栽框内的平均 logit 达到或超过零。"]
    if diag["stage"] == "C5":
        lines += ["", "至少半数漏报图在框内已有正向分类响应，整图平均后仍判为阴性。按事先规定的判据，编辑 C5 最后一个模块的 MLP 输出权重。"]
    else:
        lines += ["", f"C4 干预可配对 {diag['c4_matched_n']} 张。用全图均值分别替换框内和等面积背景特征，"
                  f"框内干预相对背景造成的额外 logit 下降中位数为 {_number(diag['c4_median_difference'])}。"
                  + ("按正中位数判据进入 C4 编辑。" if diag["stage"] == "C4" else "诊断未满足编辑判据，实验只比较推理规则。")]
    cells = []
    for r in diag["errors"]:
        heat = out/"diagnostic"/"fn_images"/(r["id"]+".jpg")
        image = f"[{r['id']}]({_url(heat,out)})" if heat.is_file() else r["id"]
        cells.append([image, _number(r["image_logit"]), _number(r.get("inside")),
                      _number(r.get("outside")), _number(r.get("matched_background")), _number(r.get("c4_difference"))])
    _table(lines, ["开发图像", "整图 logit", "框内", "框外", "等面积背景", "C4 额外下降"], cells)


def render(out, project=None):
    """Create 实验报告.md and 逐图对照.csv after verifying all holdout image decisions."""
    out = Path(out).resolve()
    split, selection, final = [_read(out / name) for name in ("split.json", "selection.json", "final.json")]
    raw, decisions = _verify(out, split, selection, final)
    methods = final["methods"]
    primary = selection["adopt"]
    baseline = methods["baseline"]["plant"]
    main = methods[primary]
    n = len(split["hold"])
    lines = ["# 原始图像上的盆栽分类实验", "",
             f"开发集选定了**{NAMES[primary]}**（`{main['name']}`）。在独立保留的 {n} 张确认图上，"
             f"盆栽 F1 从 {_number(baseline['f1'])} 变为 {_number(main['plant']['f1'])}，"
             f"找回 {len(main['changes']['fixed_fn'])} 张原有漏报，新增 {len(main['changes']['new_fp'])} 张误报。"
             f"小目标命中由 {baseline['small_tp']}/{baseline['small_n']} 变为 "
             f"{main['plant']['small_tp']}/{main['plant']['small_n']}。", "",
             f"原模型取第 21 轮权重。在原验证集内，按盆栽标签、原模型是否报阳和小目标状态分层，得到"
             f" {len(split['dev'])} 张开发图和 {n} 张确认图。候选编辑所用的 {len(split['train_calibration'])} 张校准图来自训练集。"
             "开发集用于诊断和选参，确认集按已锁定的选择比较。该确认集来自课程验证集，参加过原基线训练轮次的选择。", "",
             f"确认集含 {baseline['tp']+baseline['fn']} 张盆栽正例、{baseline['fp']+baseline['tn']} 张负例和 "
             f"{baseline['ignored']} 张困难标签图。正例中，原图上最大盆栽标注框面积严格小于整图 5% 的归为小目标。"
             "盆栽分类指标排除该类的困难标签。检测和分割各自使用对应任务的原始标注。", ""]
    _diagnosis(lines, out, selection)
    lines += ["## 开发集如何选参", "",
              "分类阈值对照只调整盆栽阳性判定阈值。FCOS 对照保留分类阈值 0.5，分类阴性但最高盆栽检测分达到阈值时改判阳性。"
              "两种编辑各从四个候选中选择，每个候选最多修改同一权重矩阵的八列。"
              "族内依次比较盆栽 F1、小目标召回、新增误报数和改动幅度。"
              "全局选择要求盆栽 F1 高于原模型，再依次比较前三项。完全持平时依次优先原模型、分类阈值、FCOS、固定编辑、语言模型编辑。"]
    entries = []
    for k in raw:
        choice = selection["choices"][k]
        dev = choice["development"]
        entries.append([NAMES[k], choice["name"], choice["threshold"],
                        choice["detection"] if choice["detection"] is not None else "—",
                        _number(dev["f1"]), f"{dev['small_tp']}/{dev['small_n']}", len(choice["changes"]["new_fp"])])
    _table(lines, ["方法", "锁定候选", "分类阈值", "检测补正阈值", "盆栽 F1", "小目标命中", "新增误报"], entries)
    lines.append("## 确认集结果")
    entries, task_rows, transitions = [], [], []
    for k in raw:
        p, t, changes = (methods[k][key] for key in ("plant","tasks","changes"))
        entries.append([NAMES[k], *[p[key] for key in ("tp","fp","fn","tn")],
                        *[_number(p[key]) for key in ("precision","recall","f1")],
                        f"{p['small_tp']}/{p['small_n']}",_number(p["small_recall"])])
        task_rows.append([NAMES[k], *[_number(t[key]) for key in ("f1","mAP50","mIoU","mean")]])
        transitions.append([NAMES[k], *[len(changes[key]) for key in CHANGE_KEYS]])
    _table(lines, ["方法", "TP", "FP", "FN", "TN", "精确率", "召回率", "盆栽 F1", "小目标命中", "小目标召回"], entries)
    _table(lines, ["方法", "20 类宏 F1", "检测 mAP50", "分割 mIoU", "三项均值"], task_rows)
    _table(lines, ["相对原模型", *CHANGE_NAMES], transitions)
    for k in raw:
        if k in ("baseline", primary):
            continue
        indices = [i for i in range(n) if raw[k][i]["label"] != 0 and decisions[k][i] != decisions[primary][i]]
        won = sum(decisions[primary][i] == (raw[k][i]["label"] == 1) for i in indices)
        lines += [f"- {NAMES[primary]}与{NAMES[k]}在 {len(indices)} 张有效标签图上的判定不同。其中主选判对 {won} 张，对照判对 {len(indices)-won} 张。"]
    lines += ["", "## 哪些图的判定发生变化", "",
              "每格依次给出盆栽分类概率、最高盆栽检测分和最终判定。概率和检测分均取自相应模型的原始输出。"
              "表内包括各方法相对原模型的全部有效标签翻转，以及原模型漏报后仍未被任何方法找回的图。"]
    cases = []
    for i, r in enumerate(raw["baseline"]):
        y = r["label"]
        changed = any(decisions[k][i] != decisions["baseline"][i] for k in raw)
        if y == 0 or not (changed or y == 1 and not decisions["baseline"][i]):
            continue
        iid = r["id"]
        ref = f"[{iid}]({_url(_original(iid, project), out)})" if project else iid
        cells = [ref, "有" if y == 1 else "无", "是" if r["small"] else "否"]
        for k, rows in raw.items():
            end = "阳" if decisions[k][i] else "阴"
            cells.append(f"{rows[i]['prob']:.4f} / {rows[i]['det']:.4f} / {end}")
        cases.append(cells)
    _table(lines, ["原图", "真值", "小目标", *[NAMES[k] for k in raw]], cases)
    lines += ["## 结果文件与核验", "",
              f"[全部 {n} 张图的逐图对照](逐图对照.csv) 保留原始概率、最高盆栽检测分、二元判定和分类对错。"
              "已从原始逐图数据单独重算所有分类决策、20 类宏 F1、四类翻转及小目标命中。"
              "检测和分割的绝对指标取自三头评估汇总，推理规则组已核对这两项与原模型一致。", "",
              "[划分](split.json) · [开发集选参记录](selection.json) · [确认集汇总](final.json) · [逐图诊断](diagnostic/diagnosis.json)"]
    for family, item in final.get("checkpoints", {}).items():
        name = item["file"]
        lines += ["", f"{NAMES[family]}完整权重文件 `{name}`，SHA-256 为 `{item['sha256']}`。"]
    _csv(out, project, raw, decisions)
    (out/"实验报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return out/"实验报告.md", out/"逐图对照.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project", type=Path)
    args = parser.parse_args()
    render(args.out, args.project)
