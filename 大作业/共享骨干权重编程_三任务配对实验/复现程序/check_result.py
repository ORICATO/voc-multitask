"""Independently verify the shared-stem run and write a Chinese Markdown report.

python check_result.py --out RUN_DIR --weights BASELINE_PT --split SPLIT_TRAINVAL_TXT

Reads CPU checkpoint tensors, ID lists and saved scores. Requires no images,
GPU, model code or inference. Exits with an error on inconsistent records.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch


METRICS = ("f1", "mAP50", "mIoU")
KEYS = ("backbone.stem.0.weight", "backbone.stem.0.bias")
CONDITIONS = ("clean", "contrast", "noise")
FAMILIES = ("control", "llm")
LABELS = dict(clean="原图", contrast="低对比度", noise="高斯噪声",
              baseline="原始模型", control="固定规则", llm="语言模型程序")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def hash_json(value):
    return hashlib.sha256(packed(value)).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_hash(items):
    digest = hashlib.sha256()
    for key in sorted(items):
        tensor = items[key]
        digest.update(packed([key, str(tensor.dtype), list(tensor.shape)]))
        digest.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as err:
        if "mmap" not in str(err):
            raise
        return torch.load(path, map_location="cpu", weights_only=True)


def verify_split(path, protocol, cfg):
    require(file_hash(path) == protocol["split_sha256"], "Original ID file hash mismatch")
    ids = sorted(x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip())
    require(len(ids) == len(set(ids)) == 1573, "Duplicate IDs or wrong trainval size")
    random.Random(cfg["seed"]).shuffle(ids)
    cut = round(len(ids) * cfg["train_ratio"])
    train, val = ids[:cut], ids[cut:]
    require((len(train), len(val)) == (1258, 315) and val == protocol["val_ids"],
            "Baseline split differs from the declared 1258/315 partition")
    ordered = sorted(train, key=lambda x: (hashlib.sha256(("shared-v1/" + x).encode()).digest(), x))
    require(ordered[:48] == protocol["calibration_ids"] and ordered[48:240] == protocol["dev_ids"],
            "Calibration/development IDs disagree with the deterministic split")
    return val


def delta(scores, reference):
    return {m: scores[m] - reference[m] for m in METRICS}


def check_scores(scores, n):
    require(scores["n"] == n, "Evaluation count mismatch")
    for key in METRICS:
        require(math.isfinite(scores[key]) and 0 <= scores[key] <= 1, f"Invalid {key}")
    for key, field in (("mAP50", "per_class_ap"), ("mIoU", "per_class_iou")):
        values = scores[field]
        require(len(values) == 20 if key == "mAP50" else 0 < len(values) <= 21,
                f"Invalid number of classes in {field}")
        require(all(0 <= v <= 1 and math.isfinite(v) for v in values.values()), f"Invalid {field}")
        expected = math.fsum(values.values()) / len(values)
        require(math.isclose(expected, scores[key], rel_tol=0, abs_tol=1e-12), f"Invalid mean {key}")


def audit(out, weights, split):
    protocol = load_json(out / "protocol.json")
    baseline = load_json(out / "baseline.json")
    lock = load_json(out / "selection.json")
    inputs = load_json(out / "final_inputs.json")
    final = load_json(out / "final.json")
    run_id = hash_json(protocol)
    require(all(obj["run_id"] == run_id for obj in (baseline, lock, final)), "Protocol hash mismatch")
    require(file_hash(weights) == protocol["weights_sha256"], "Baseline checkpoint hash mismatch")
    base = checkpoint(weights)
    val = verify_split(split, protocol, base["args"])
    state = base["model"]
    stem = {k: state[k] for k in KEYS}
    stem_hash = tensor_hash(stem)
    budget = sum(v.numel() for v in stem.values())
    require(budget == 6272, "Unexpected stem size")
    for obj in (lock, final):
        require(obj["allowed_keys"] == list(KEYS) and obj["edit_budget_elements"] == budget,
                "Edit scope differs from the declared stem")
    require(lock["unmodified_state_sha256"] == tensor_hash({k: v for k,v in state.items() if k not in KEYS}),
            "The sealed non-stem state differs from the baseline")
    require(file_hash(out / "selection.json") == inputs["selection_sha256"] and
            all(final[k] == inputs[k] for k in ("selection_sha256", "validation_sha256")),
            "Final evaluation does not reference this selection and validation fingerprint")

    def raw(stage, family, name, condition, sha):
        record = load_json(out / "evaluations" / stage / family / name / (condition + ".json"))
        ids = protocol["dev_ids"] if stage == "dev" else val
        data_hash = protocol["dev_data_sha256"] if stage == "dev" else inputs["validation_sha256"]
        require(record["key"] == hash_json([run_id, stage, ids, data_hash, sha, condition])
                and record["patch_sha256"] == sha and record["condition"] == condition,
                f"Evaluation identity mismatch in {stage}/{family}/{name}/{condition}")
        check_scores(record["metrics"], len(ids))
        return record["metrics"]

    dev = {c: raw("dev", "baseline", "original", c, stem_hash) for c in CONDITIONS}
    drops = {c: delta(dev["clean"], dev[c]) for c in CONDITIONS[1:]}
    qualified = [c for c in CONDITIONS[1:] if min(drops[c].values()) >= 0.01]
    target = max(qualified, key=lambda c: min(drops[c].values()), default=None)
    require(baseline["metrics"] == dev and baseline["drops"] == drops
            and all(obj["target"] == target for obj in (baseline, lock, final)),
            "Target selection differs from the development-only rule")
    families = FAMILIES if target else ()
    require(len(lock["candidates"]) == 4 * len(families) and set(lock["champions"]) == set(families)
            and final["champions"] == lock["champions"], "Invalid candidate / champion manifest")
    ranks, edits = {}, {}
    for family in families:
        rows = [r for r in lock["candidates"] if r["family"] == family]
        require(len(rows) == len({r["candidate"] for r in rows}) == 4, f"Invalid {family} candidates")
        for index, row in enumerate(rows):
            checks = {c: raw("dev", family, row["candidate"], c, row["patch_sha256"]) for c in ("clean", target)}
            dc, dt = (delta(checks[c], dev[c]) for c in ("clean", target))
            eligible = min(dc.values()) >= -0.01 and min(dt.values()) > 0
            rank = [eligible, min(dt.values()), min(dc.values()), sum(checks[target][m] for m in METRICS) / 3, -index]
            require(row["metrics"] == checks and row["delta_clean"] == dc and row["delta_target"] == dt
                    and row["eligible"] == eligible and row["rank"] == rank,
                    f"Development record mismatch for {family}/{row['candidate']}")
        best = max(rows, key=lambda r: r["rank"])
        item = lock["champions"][family]
        require(all(item[k] == v for k,v in best.items()), f"Wrong champion for {family}")
        ranks[family] = best["rank"]
        path = out / item["patch_file"]
        require(file_hash(path) == item["file_sha256"], f"Patch file hash mismatch for {family}")
        patch = checkpoint(path)
        require(set(patch) == set(KEYS) and tensor_hash(patch) == item["patch_sha256"], f"Invalid patch for {family}")
        for k in KEYS:
            require(patch[k].shape == stem[k].shape and patch[k].dtype == stem[k].dtype == torch.float32 and
                    torch.isfinite(patch[k]).all(), f"Invalid replacement for {k}")
        edits[family] = sum(torch.count_nonzero(patch[k] != stem[k]).item() for k in KEYS)
    winner = max(ranks, key=ranks.get, default=None)
    eligible = bool(winner and ranks[winner][0])
    require(lock["winner"] == final["winner"] == winner and lock["eligible"] == final["dev_eligible"] == eligible
            and final["no_eligible_target"] == (target is None), "Development winner mismatch")
    if winner:
        exported = final["checkpoint"]
        path = out / exported["file"]
        require(file_hash(path) == exported["sha256"], "Winner checkpoint hash mismatch")
        full = checkpoint(path)
        item = lock["champions"][winner]
        require(full["args"] == base["args"] and full["source_weights_sha256"] == protocol["weights_sha256"]
                and full["family"] == winner and full["candidate"] == item["candidate"]
                and full["patch_sha256"] == item["patch_sha256"], "Winner provenance mismatch")
        saved = full["model"]
        require(set(saved) == set(state), "Winner state dictionary has missing or extra keys")
        require(tensor_hash({k: v for k,v in saved.items() if k not in KEYS}) == lock["unmodified_state_sha256"]
                and tensor_hash({k: saved[k] for k in KEYS}) == item["patch_sha256"],
                "Unexpected changes in winner checkpoint")
    else:
        require(final["checkpoint"] is None, "Unexpected winner checkpoint")
    require(set(final["metrics"]) == {"baseline", *families} and final["validation_count"] == len(val),
            "Unexpected final families or validation count")
    raw_final = {}
    for family in ("baseline", *families):
        item = lock["champions"].get(family, {"candidate":"original", "patch_sha256":stem_hash})
        raw_final[family] = {c: raw("final", family, item["candidate"], c, item["patch_sha256"]) for c in CONDITIONS}
        require(raw_final[family] == final["metrics"][family], f"Final aggregate mismatch for {family}")
    return render(raw_final, target, lock, edits)


def render(scores, target, lock, edits):
    lines = ["# 共享骨干权重编辑独立核验", "",
             "从原始训练验证 ID 清单及基线配置重建了 1,258 张训练图和 315 张验证图。"
             "48 张校准图与 192 张开发图均来自训练集，两组互斥，也均与验证集互斥。", ""]
    if target:
        winner = lock["winner"]
        lines += [f"开发集选出的扰动为{LABELS[target]}，排序第一的是{LABELS[winner]}程序"
                  f" `{lock['champions'][winner]['candidate']}`。"
                  f"该候选{'达到' if lock['eligible'] else '未达到'}开发集入选实用阈值。", "",
                  "| 家族 | 开发集选中候选 | 与基线数值不同的 stem 参数 / 可编辑参数 |",
                  "|---|---|---:|"]
        for f, n in edits.items():
            lines.append(f"| {LABELS[f]} | `{lock['champions'][f]['candidate']}` | {n:,} / 6,272 |")
        lines += ["", "两份候选补丁仅含 stem 卷积的权重与偏置。完整胜出检查点的键集合与基线相同，"
                  "其余权重和缓冲区的形状、类型及字节指纹均与基线一致。", ""]
    else:
        lines += ["开发集的两种扰动均未满足目标筛选阈值，本轮仅有原始模型评估记录。", ""]
    lines += ["## 315 张验证图上的实际指标", "",
              "分数以百分数表示。括号内为相对同一输入条件下原始模型的变化，单位为百分点。"
              "三项同升按三个未舍入的差值均大于零判断。", "",
              "| 输入 | 模型 | 分类 macro-F1 | 检测 mAP50 | 分割 mIoU | 三项同升 |",
              "|---|---|---:|---:|---:|---|"]
    gains = {}
    for c in CONDITIONS:
        for family, rows in scores.items():
            ds = delta(rows[c], scores["baseline"][c])
            cells = [f"{100*rows[c][m]:.3f}" for m in METRICS]
            up = min(ds.values()) > 0
            label = "基准"
            if family != "baseline":
                cells = [f"{v} ({100*ds[m]:+.3f})" for v,m in zip(cells,METRICS)]
                label = "是" if up else "否"
                gains.setdefault(family, []).append(c if up else None)
            lines.append(f"| {LABELS[c]} | {LABELS[family]} | " + " | ".join(cells) + f" | {label} |")
    for family, conditions in gains.items():
        names = "、".join(LABELS[c] for c in conditions if c)
        lines += ["", f"{LABELS[family]}在{names}上三项同升。" if names else
                  f"{LABELS[family]}在三个输入条件中均未实现三项同升。"]
    lines += ["", "## 结论边界", "",
              "- 基线训练见过校准图和开发图。315 张图在本次选程序前留出，原基线训练曾据此选择轮次。",
              "- 开发阶段要求候选在目标扰动上的三项增量均为正，原图每项最多下降 1 个百分点。"
              "扰动本身的入选门槛为三项均比原图下降至少 1 个百分点。这些阈值用于实用判断，不构成统计显著性检验。",
              "- 核验逐一对照了落盘评估记录与汇总，从各类 AP 和 IoU 重算了检测与分割均值。"
              "分类使用保存的 macro-F1，未从逐图预测重新计算。结果适用于表中记录的输入条件。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "weights", "split"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.out, args.weights, args.split)
    dest = args.report or (args.out / "independent_audit.md")
    dest.write_text(report, encoding="utf-8")
    print(dest)
