"""Run the controlled YOLO26l feature-distillation experiment on one T4."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_CLOUD_ROOT", "/workspace/voc_epoch21_verify_20261204"))
STARTS = {
    "A0": (ROOT / "wsp_mix_20261206_v1/winners/historical_head/winner.pth",
           "c5f25c3175b0d5e323ee7d564cd6fac5300ffb5f651dbd4004557fa1e8e857a0", "A0_base"),
    "E21": (ROOT / "best_epoch21_model.pth",
            "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f", "raw_base"),
}
TEACHER = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
TRAIN = "7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26"
VAL = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
RULES = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
STEPS = 158
REPORT_SECONDS = 1800
PROFILE_LIMIT = 32


def allocate(pair_seconds_per_step, available_seconds):
    remaining = available_seconds - REPORT_SECONDS
    for epochs, count in ((6, 2), (4, 2), (4, 1)):
        if 1.2 * pair_seconds_per_step * STEPS * epochs * count <= remaining:
            return epochs, list(STARTS)[:count]
    return 0, []


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_hash(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def cache_hash(meta):
    evidence = {key: meta[key] for key in ("ids", "channels", "provenance", "shard_sha256")}
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def time_left(deadline):
    if time.time() >= deadline:
        raise TimeoutError("Feature-distillation deadline reached")


class DeadlineDataset:
    def __init__(self, dataset, deadline):
        self.dataset = dataset
        self.deadline = deadline

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        time_left(self.deadline)
        return self.dataset[index]

    def __getattr__(self, name):
        return getattr(self.dataset, name)


class Experiment:
    def __init__(self, args):
        import torch
        import run_wsp
        import evaluate_feature
        import train_feature

        self.args = args
        self.root = args.out
        self.torch = torch
        self.course = run_wsp
        self.evaluator = evaluate_feature
        self.training = train_feature
        self.root.mkdir(parents=True, exist_ok=True)
        self.status_file = self.root / "state.json"
        self.state = read(self.status_file) if self.status_file.is_file() else {}
        self.state.setdefault("start_unix", args.deadline_unix - 21600)
        self.state.setdefault("deadline_unix", args.deadline_unix)
        require(self.state["deadline_unix"] == args.deadline_unix, "The original deadline must be reused")
        time_left(args.deadline_unix)
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1
                and "T4" in torch.cuda.get_device_name(0), "Expected one Tesla T4")
        require(str(torch.__version__) == "2.10.0+cu128", "Unexpected student PyTorch build")
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        split = read(args.split)
        train, val = split["train"], split["validation"]
        require(len(train) == 1258 and len(val) == 315 and len(set(train + val)) == 1573
                and id_hash(train) == TRAIN and id_hash(val) == VAL, "Unexpected ordered course split")
        require(sha(self.course.RULE_PATH / "overall_rules.py") == RULES, "Unexpected joint rules")
        require(sha(args.weights) == TEACHER, "Unexpected official YOLO26l weights")
        self.paths = {name: (getattr(args, name.lower()), digest, label)
                      for name, (_, digest, label) in STARTS.items()}
        for path, digest, _ in self.paths.values():
            require(sha(path) == digest, f"Unexpected student checkpoint SHA-256: {path}")
        provenance = dict(
            teacher_sha256=TEACHER, train_ids_sha256=TRAIN, validation_ids_sha256=VAL,
            split_sha256=sha(args.split), rules_sha256=RULES,
            students={name: row[1] for name, row in self.paths.items()},
            code={p.name: sha(p) for p in (HERE / "run_feature.py", HERE / "train_feature.py",
                                           HERE / "feature_cache.py", HERE / "evaluate_feature.py",
                                           HERE / "cloud_yolo26_feature_kd.sh")},
            dataset=str(args.data_root.resolve()), gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        )
        require(provenance == self.state.get("provenance", provenance), "Inputs changed during this run")
        self.publish("checking_inputs", provenance=provenance)
        self.train_ids, self.val_ids = train, val
        self.train_ds = self.dataset(train)
        self.val_ds = self.dataset(val)

    def publish(self, status, **data):
        self.state.update(status=status, updated_unix=time.time(), **data)
        write(self.status_file, self.state)
        print(status, json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)

    def dataset(self, ids):
        return DeadlineDataset(self.course.VOCMultiTask(
            self.args.data_root, ids, False, canvas=512, with_original=True,
        ), self.args.deadline_unix)

    def load(self, name):
        path, digest, _ = self.paths[name]
        cp = self.course.load_checkpoint(path)
        cfg = cp["args"]
        require([cfg[key] for key in ("canvas", "class_threshold", "score_threshold", "nms_iou")]
                == [512, .5, .05, .6], f"Unexpected inference settings for {name}")
        require(cp.get("joint_recipe", self.course.RULE) == self.course.RULE, f"Unexpected joint recipe for {name}")
        return self.course.checked_model(cp["model"]), cp, digest

    def release(self):
        gc.collect()
        self.torch.cuda.empty_cache()

    def baseline_scores(self):
        for name, (_, digest, label) in self.paths.items():
            existing = self.root / "score" / (label + ".json")
            ledger = self.root / "score" / (label + ".jsonl.gz")
            if existing.is_file() and ledger.is_file():
                cached = read(existing)
                if cached["checkpoint_sha256"] == digest and cached["ledger_sha256"] == sha(ledger):
                    continue
            self.publish("reference_evaluation", start=name)
            model, cp, _ = self.load(name)
            self.evaluator.score_one(model, self.val_ds, cp["args"], self.val_ids, label, self.root,
                                     checkpoint_sha256=digest)
            del model, cp
            self.release()

    def cache(self, probe):
        path = self.args.cache_dir
        meta = read(path / "cache_manifest.json")
        required_ids = self.train_ids[:PROFILE_LIMIT] if probe else self.train_ids
        require(meta["ids"][:len(required_ids)] == required_ids
                and meta["images"] == len(meta["ids"]) and meta["views"] == 2 * meta["images"]
                and (probe or meta["ids"] == required_ids)
                and all((path / (iid + ".npz")).is_file() for iid in required_ids), "Incomplete teacher cache")
        require(meta["channels"] == [256, 512], "Unexpected YOLO26l feature channels")
        return meta

    def profile(self):
        self.baseline_scores()
        profile_path = self.root / "profile.json"
        if profile_path.is_file():
            return
        cache = self.cache(probe=True)
        self.publish("profiling")
        for batch in (4, 2):
            profiles = {}
            for kind in ("GT", "FKD"):
                model, cp, _ = self.load("A0")
                try:
                    profiles[kind] = self.training.profile(
                        model, self.train_ds, self.train_ids[:PROFILE_LIMIT], self.args.cache_dir,
                        cache["channels"], batch=batch, seed=42, fkd=(kind == "FKD"),
                        deadline=self.args.deadline_unix,
                    )
                except self.torch.cuda.OutOfMemoryError:
                    break
                finally:
                    del model, cp
                    self.release()
            if len(profiles) == 2:
                require(profiles["FKD"]["independent_feature_head_grad_norm"] > 0,
                        "Feature loss failed to reach the student detection head")
                write(profile_path, dict(batch=batch, arms=profiles))
                self.publish("profile_complete", batch=batch, profile=profiles)
                return
        raise RuntimeError("Both supported physical batches exceeded the T4 memory during profiling")

    def score_student(self, start, arm, protocol, epoch, label):
        result_path = self.root / "receipts" / (label + ".json")
        out = self.root / "checkpoints" / (label + ".pth")
        ledger = self.root / "score" / (label + ".jsonl.gz")
        scored = self.root / "score" / (label + ".json")
        valid_export = False
        if result_path.is_file() and out.is_file():
            saved = read(result_path)
            valid_export = saved["epoch"] == epoch and saved["checkpoint_sha256"] == sha(out)
        if valid_export and ledger.is_file() and scored.is_file():
            saved_score = read(scored)
            if (saved["checkpoint_sha256"] == saved_score["checkpoint_sha256"]
                    and saved_score["ledger_sha256"] == sha(ledger)):
                return
        for stale in (ledger, scored):
            if stale.is_file():
                stale.replace(stale.with_suffix(stale.suffix + ".previous"))
        self.publish("scoring_student", arm=label, epoch=epoch)
        model, cp, _ = self.load(start)
        report = saved if valid_export else self.training.export(model, arm, protocol, epoch, out, source_checkpoint=cp)
        write(result_path, dict(report, epoch=epoch))
        exported = self.course.load_checkpoint(out)
        model.load_state_dict(exported["model"], strict=True)
        del exported
        self.evaluator.score_one(model.eval(), self.val_ds, cp["args"], self.val_ids, label, self.root,
                                 checkpoint_sha256=report["checkpoint_sha256"])
        del model, cp
        self.release()

    def run_pair(self, start, seed, settings, cache):
        epochs = settings["epochs"]
        types = ("GT", "FKD")
        names = {kind: f"{start}_{kind}_s{seed}" for kind in types}
        arms = {kind: self.root / "training" / name for kind, name in names.items()}
        protocols = {kind: dict(
            batch=settings["batch"], seed=seed, fkd=(kind == "FKD"), epochs=epochs,
            start_sha=self.paths[start][1], provenance=settings["provenance"],
        ) for kind in types}
        cap = self.args.deadline_unix - REPORT_SECONDS
        try:
            for epoch in range(1, epochs + 1):
                for kind in types:
                    if self.training.checkpoint_path(arms[kind], epoch).is_file():
                        continue
                    time_left(cap)
                    self.publish("training_epoch", arm=names[kind], epoch=epoch, planned_epochs=epochs)
                    model, cp, _ = self.load(start)
                    try:
                        history = self.training.train_epoch(
                            model, self.train_ds, self.train_ids, self.args.cache_dir, cache["channels"],
                            arms[kind], protocols[kind], epoch, deadline=cap,
                        )
                    finally:
                        del model, cp
                        self.release()
                    write(arms[kind] / f"epoch_{epoch:02d}.json", history)
                    self.publish("epoch_complete", arm=names[kind], epoch=epoch, history=history)
        except TimeoutError:
            self.publish("training_time_limit", start=start, seed=seed)
        common = next((epoch for epoch in range(epochs, 0, -1) if all(
            self.training.checkpoint_path(arms[kind], epoch).is_file() for kind in types)), 0)
        if not common:
            return None
        labels = {kind: name if common == epochs else f"{name}_e{common}" for kind, name in names.items()}
        result_path = self.root / "comparisons" / labels["FKD"] / "run_result.json"
        for kind in types:
            self.score_student(start, arms[kind], protocols[kind], common, labels[kind])
        if result_path.is_file():
            previous = read(result_path)
            if all(previous["arms"][label]["ledger_sha256"] ==
                   read(self.root / "score" / (label + ".json"))["ledger_sha256"] for label in labels.values()):
                return previous
        result = self.evaluator.compare(self.root, self.paths[start][2], labels["GT"], labels["FKD"], repeats=2000)
        result.update(epochs=common, planned_epochs=epochs, start=start, seed=seed)
        write(result_path, result)
        return result

    def run(self):
        self.baseline_scores()
        cache = self.cache(probe=False)
        profile = read(self.root / "profile.json")
        pair_speed = sum(profile["arms"][arm]["seconds_per_step"] for arm in ("GT", "FKD"))
        path = self.root / "training_config.json"
        provenance = dict(self.state["provenance"], cache_content_sha256=cache_hash(cache))
        if path.is_file():
            settings = read(path)
            require(settings["provenance"] == provenance, "Training configuration provenance changed")
        else:
            epochs, starts = allocate(pair_speed, self.args.deadline_unix - time.time())
            settings = dict(epochs=epochs, starts=starts, batch=profile["batch"], effective_batch=8,
                            profile=profile, provenance=provenance, steps_per_epoch=STEPS)
            write(path, settings)
        prior_results = {}
        for result_path in (self.root / "comparisons").glob("*/run_result.json"):
            result = read(result_path)
            key = (result["start"], result["seed"])
            if key not in prior_results or result["epochs"] > prior_results[key]["epochs"]:
                prior_results[key] = result
        comparisons = list(prior_results.values())

        def remember(result):
            if result is not None:
                prior_results[result["start"], result["seed"]] = result
                comparisons[:] = sorted(prior_results.values(), key=lambda r: (r["seed"], r["start"]))

        metadata = dict(status="in_progress", planned_epochs=settings["epochs"], budget_hours=6,
                        settings=settings, coverage=cache["coverage"], completed_pairs=[])
        try:
            for start in settings["starts"]:
                result = self.run_pair(start, 42, settings, cache)
                if result is not None:
                    remember(result)
                    self.evaluator.write_report(self.root, comparisons, metadata)
            qualified = [r["start"] for r in comparisons if r["passes"] and r["epochs"] == settings["epochs"]]
            for start in qualified:
                required = 1.2 * pair_speed * STEPS * settings["epochs"] + REPORT_SECONDS + 480
                if self.args.deadline_unix - time.time() < required:
                    break
                result = self.run_pair(start, 43, settings, cache)
                remember(result)
        finally:
            completed = [(r["start"], r["seed"], r["epochs"]) for r in comparisons]
            complete = len([r for r in comparisons if r["seed"] == 42 and r["epochs"] == settings["epochs"]]) == 2
            status = "complete" if complete else ("partial" if comparisons else "incomplete")
            metadata.update(status=status, completed_pairs=completed)
            self.evaluator.write_report(self.root, comparisons, metadata)
            write(self.root / "completion.json", dict(metadata=metadata, comparisons=comparisons))
            self.publish(status, completed_pairs=completed, planned_epochs=settings["epochs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "profile", "run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--raw", dest="e21", type=Path, default=STARTS["E21"][0])
    parser.add_argument("--a0", type=Path, default=STARTS["A0"][0])
    parser.add_argument("--deadline-unix", type=float, required=True)
    args = parser.parse_args()
    experiment = Experiment(args)
    try:
        if args.stage == "preflight":
            experiment.baseline_scores()
        elif args.stage == "profile":
            experiment.profile()
        else:
            experiment.run()
    except Exception as error:
        experiment.publish("failed", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
