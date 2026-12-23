"""Verify the KD term in archived VOC_1214 losses without changing training runs."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BUNDLE = PROJECT / "最新模型_VOC_1214"
REF = BUNDLE / "模型与对照/VOC_1214"
EXP = REF / "experiments"
TMP = PROJECT / "tmp/voc1214"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def idsha(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def task_loss(x):
    det = x["varifocal"] + 3 * x["giou"] + 0.75 * x["dfl"]
    seg = x["ce"] + 0.5 * x["dice"] + 0.35 * x["aux"]
    return 4 * x["bce"] + 0.45 * det + 1.8 * seg


def main():
    train = (REF / "splits/train_ids.txt").read_text("utf-8-sig").split()
    val = (REF / "splits/validation_ids.txt").read_text("utf-8-sig").split()
    folds = read(REF / "splits/folds.json")
    assert len(set(train + val)) == 1573 and len(val) == 315 and set(folds) == set(train)
    init = sha(BUNDLE / "复现数据/预训练权重/convnextv2_base_22k_224_ema.pt")
    teacher = sha(BUNDLE / "复现数据/预训练权重/rtdetrv2_r50vd_6x_coco_ema.pth")
    locked = read(REF / "recipe/locked.json")
    assert locked["epoch"] == 30 and locked["core"]["kd"] == 1
    assert locked["core"]["weights"] == [4., 0.45, 1.8]
    records, rates, configs = [], {}, {}
    for run in ("A0", "D0", "A1", "D1", "A2", "D2", "Full"):
        folder = EXP / "training" / run
        cfg = read(folder / "config.json")
        configs[run] = cfg
        kd = int(not run.startswith("A"))
        fold = -1 if run == "Full" else int(run[-1])
        args = dict(locked["core"], fold=fold, run=run, kd=kd)
        assert {"kd": 0, **cfg["args"]} == args
        fit = [i for i in train if folds[i] != fold]
        held = [i for i in train if folds[i] == fold]
        assert (cfg["train_hash"], cfg["held_hash"]) == (idsha(fit), idsha(held))
        assert cfg["init"] == init
        assert cfg.get("teacher", {}).get("sha") == (teacher if kd else None)
        for key, digest in cfg["source_hash"].items():
            src = REF / "src" / (key + ".py")
            if key == "train" and run in ("A0", "A1"):
                src = TMP / run / "train.py"
            assert sha(src) == digest, (run, src)
        done = read(folder / "complete.json")
        steps = math.ceil(len(fit) / args["batch"])
        updates = math.ceil(steps / args["accum"])
        assert not done["smoke"] and done["epochs"] == 40
        assert done["optimizer_steps"] == updates * 40 and done["batches"] == steps * 40
        history = [{k: float(v) for k, v in x.items()} for x in rows(folder / "loss.csv")]
        assert len(history) == 40
        rates[run] = [x["head_lr"] for x in history]
        errors = []
        for ep, x in enumerate(history, 1):
            assert ep == x["epoch"] and x["step"] == ep * steps
            assert ("kd" in x) == bool(kd)
            residual = x["total"] - task_loss(x)
            if kd:
                assert x["kd"] > 0
                if ep <= 3:
                    # An epoch-average of gain*KD cannot be recovered as mean(gain)*mean(KD).
                    assert (ep - 1) / 3 < residual / x["kd"] < ep / 3
                    continue
            errors.append(abs(residual - x.get("kd", 0)))
        assert max(errors) < 1e-5
        x = history[29]
        records.append([run, len(fit), len(held), kd, 30 * updates,
                        f'{x["total"]:.7f}', f"{task_loss(x):.7f}",
                        f'{x.get("kd", 0):.7f}', f"{max(errors):.3g}"])
    assert len({c["init_state"] for c in configs.values()}) == 1
    for fold in range(3):
        a, d = f"A{fold}", f"D{fold}"
        for k in ("train_hash", "held_hash", "init_state", "backbone_state", "device",
                  "steps_per_epoch", "software", "parameters"):
            assert configs[a][k] == configs[d][k]
        assert rates[a] == rates[d]

    scores = rows(EXP / "checkpoint_scores.csv")
    for ep in (20, 30, 40):
        db = {x["run"]: x for x in scores if x["mode"] == "native"
              and x["checkpoint"] == f"fp32_e{ep}_576" and x["run"] in configs}
        assert len(db) == 6
        for run, row in db.items():
            assert row["sha256"] == sha(TMP / run / f"ema_{ep}.pt")
        delta = [100 * (float(db[f"D{i}"]["AP50"]) - float(db[f"A{i}"]["AP50"])) for i in range(3)]
        print(f"epoch {ep}: mean AP50 difference {statistics.mean(delta):+.4f} pp")

    with (HERE / "训练损失核验.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["组别", "训练数", "内部留出数", "蒸馏系数上限", "第30轮累计更新次数",
                      "第30轮总损失", "第30轮真值损失加权和", "第30轮蒸馏项", "核算最大绝对误差（排除蒸馏预热轮）"])
        out.writerows(records)
    print("Verified 7 training histories and 18 EMA checkpoint hashes.")


if __name__ == "__main__":
    main()
