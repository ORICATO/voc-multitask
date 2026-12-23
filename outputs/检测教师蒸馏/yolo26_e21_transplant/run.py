"""Run the fixed E21 four-arm YOLO transplant study, with epoch-boundary recovery."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import site
import time


DEV_ARMS = ("fcos3", "head", "neck", "neck_kd")
FROZEN = ("backbone.", "heads.classification.", "heads.segmentation.")
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
YOLO_SHA = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
SPLIT_SHA = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
RULE_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
VAL_SHA = "19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_torch(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def lock_selection(reports):
    epoch = max(range(2, 7), key=lambda e: (reports["neck"][e]["joint"]["mean"], -e))

    def rank(arm):
        row = reports[arm][epoch]
        joint = row["joint"]
        return joint["mean"], joint["map50"], joint["targets"]["tiny_detect"][0], -row["parameters"]

    return {"epoch": epoch, "winner": max(("head", "neck", "neck_kd"), key=rank)}


def optimizer_batches(indices, physical):
    if physical not in (1, 2, 4, 8):
        raise ValueError("Physical batch must divide the effective batch of eight")
    for start in range(0, len(indices), 8):
        effective = indices[start:start + 8]
        yield [effective[i:i + physical] for i in range(0, len(effective), physical)]


def load_deployment(checkpoint, device="cuda"):
    import torch
    import run_wsp as course
    from transplant_model import build_model
    from ultralytics.nn.tasks import DetectionModel

    package = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arm = package["arm"]
    backbone = course.build_backbone(None, pretrained=False)
    base = course.MultiTaskModel(backbone, course.MultiTaskHeads())
    template = None if arm == "fcos3" else DetectionModel("yolo26l.yaml", verbose=False)
    model = build_model(arm, base, template).to(device).float().eval()
    model.load_state_dict(package["model"], strict=True)
    return model


def check_prediction_invariance(torch, source, transplanted, samples):
    images = torch.stack([item["image"] for item in samples]).cuda()
    geometry = [item["geometry"] for item in samples]
    forwards = 0

    def count(_module, _inputs, _output):
        nonlocal forwards
        forwards += 1

    handle = transplanted.backbone.register_forward_hook(count)
    try:
        with torch.inference_mode():
            expected = source(images, geometry)
            actual = transplanted(images, geometry)
            for name in ("classification", "segmentation"):
                assert torch.equal(actual[name], expected[name]), name
            assert len(transplanted.predict(actual, geometry)) == len(samples)
    finally:
        handle.remove()
    assert forwards == 1, forwards


class Study:
    def __init__(self, args):
        if os.environ.get("VOC_YOLO_SITE"):
            site.addsitedir(os.environ["VOC_YOLO_SITE"])
        import numpy as np
        import torch
        import ultralytics
        import run_wsp as course
        import evaluate
        import transplant_model
        from selective_student import _view, epoch_plan
        from feature import feature_loss

        self.args = args
        self.torch, self.np = torch, np
        self.course, self.evaluate, self.impl = course, evaluate, transplant_model
        self.view, self.epoch_plan, self.feature_loss = _view, epoch_plan, feature_loss
        self.root = args.out
        self.root.mkdir(parents=True, exist_ok=True)
        assert ultralytics.__version__ == "8.4.30", ultralytics.__version__
        assert torch.cuda.is_available(), "CUDA is required for the fixed CloudStudio experiment"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(4)
        assert sha(args.base) == BASE_SHA and sha(args.teacher) == YOLO_SHA and sha(args.split) == SPLIT_SHA
        assert sha(course.RULE_PATH / "overall_rules.py") == RULE_SHA
        self.split = read(args.split)
        train, dev, pilot, val = (self.split[k] for k in ("train", "teacher_dev", "teacher_train", "validation"))
        assert (len(train), len(dev), len(pilot), len(val)) == (1258, 200, 1058, 315)
        assert len(set(train + val)) == 1573 and len(set(pilot + dev)) == 1258
        assert set(pilot + dev) == set(train) and digest_ids(val) == VAL_SHA
        self.restored = course.load_checkpoint(args.base)["model"]
        self.teacher = ultralytics.YOLO(str(args.teacher)).model.float().eval().requires_grad_(False)
        here = Path(__file__).parent
        self.provenance = dict(base=BASE_SHA, teacher=YOLO_SHA, split=SPLIT_SHA, rules=RULE_SHA,
                               seed=42, effective_batch=8, canvas=512, torch=str(torch.__version__),
                               gpu=torch.cuda.get_device_name(),
                               source={n: sha(here / n) for n in ("run.py", "transplant_model.py", "feature.py", "selective_student.py")})

    def seed(self):
        random.seed(42)
        self.np.random.seed(42)
        self.torch.manual_seed(42)
        self.torch.cuda.manual_seed_all(42)

    def dataset(self, key):
        return self.course.VOCMultiTask(self.args.dataset, self.split[key], False, canvas=512, with_original=True)

    def model(self, arm, teacher=None):
        self.seed()
        base = self.course.checked_model(self.restored)
        if arm in ("base", "fcos3"):
            teacher = None
        elif teacher is None:
            teacher = self.teacher
        return self.impl.build_model(arm, base, teacher).cuda().float().eval()

    def score(self, model, key, arm, ledger=None):
        return self.evaluate.score(model, self.dataset(key), arm, ledger=ledger)

    def same_frozen(self, model):
        names = {name for name in self.restored if name.startswith(FROZEN)}
        assert names
        actual = model.state_dict()
        assert {name for name in actual if name.startswith(FROZEN)} == names
        for name in names:
            assert self.torch.equal(actual[name].cpu(), self.restored[name]), f"Changed frozen tensor {name}"

    def compact(self, metrics):
        # Restrict the training checkpoint to ordinary JSON types for weights_only reload.
        return json.loads(json.dumps({key: metrics[key] for key in ("native", "joint", "parameters")}, allow_nan=False))

    def train_epoch(self, model, optimizer, dataset, arm, epoch, physical, *, profile=False):
        torch = self.torch
        active = model.configure_training(epoch)
        rate = {id(p): group["lr"] for group in active for p in group["params"]}
        for group in optimizer.param_groups:
            current = {rate[id(p)] for p in group["params"] if id(p) in rate}
            assert len(current) <= 1, "An optimizer group has conflicting stage learning rates"
            if current:
                group["lr"] = current.pop()
        is_kd = arm == "neck_kd" and epoch == 1
        if is_kd:
            self.teacher.cuda()
        indices = self.epoch_plan(dataset.ids, 42, epoch)
        if profile:
            indices = indices[:64]
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        totals = dict(images=0, steps=0, detection_loss=0., feature_loss=0.)
        grad_norm = None
        try:
            for step in optimizer_batches(indices, physical):
                optimizer.zero_grad(set_to_none=True)
                images_in_step = sum(map(len, step))
                for micro in step:
                    samples = []
                    for index, flip in micro:
                        sample = self.view(dataset[index], flip)
                        sample["image_path"] = str(Path(dataset.base) / "trainval_images" / f"{sample['image_id']}.jpg")
                        samples.append(sample)
                    images = torch.stack([sample["image"] for sample in samples]).cuda()
                    raw, adapted = model.detect_train(model.features(images))
                    det = model.detection_loss(raw, samples)
                    feature = self.feature_loss(self.teacher, samples, adapted) if is_kd else det.new_zeros(())
                    loss = det + .25 * feature
                    assert loss.ndim == 0 and bool(loss.isfinite())
                    (loss * (len(samples) / images_in_step)).backward()
                    totals["detection_loss"] += det.detach().item() * len(samples)
                    totals["feature_loss"] += feature.detach().item() * len(samples)
                    totals["images"] += len(samples)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                if grad_norm is None:
                    grad_norm = float(norm)
                    assert grad_norm > 0, f"No training signal for {arm} round {epoch}"
                optimizer.step()
                totals["steps"] += 1
                if not profile and totals["steps"] % 40 == 0:
                    print("TRAIN_PROGRESS", arm, epoch, totals["steps"], totals["images"], flush=True)
            torch.cuda.synchronize()
            assert totals["images"] == len(indices) and totals["steps"] == math.ceil(len(indices) / 8)
            return dict(epoch=epoch, **totals, first_grad_norm=grad_norm,
                        seconds=time.monotonic() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        training_order_sha256=hashlib.sha256(json.dumps(
                            [[dataset.ids[i], flip] for i, flip in indices], separators=(",", ":")).encode()).hexdigest())
        finally:
            if is_kd:
                self.teacher.cpu()

    def optimizer(self, model):
        groups = model.configure_training(2)
        return self.torch.optim.AdamW(groups, weight_decay=.01)

    def profile(self):
        path = self.root / "profile.json"
        if path.is_file():
            existing = read(path)
            assert existing["provenance"] == self.provenance
            return existing["physical"]
        ds = self.dataset("teacher_train")
        image = ds[0]["image"][None].cuda()
        transfer_model = self.model("neck")
        receipt = self.impl.verify_transfer(self.teacher.cuda(), transfer_model, image)
        self.teacher.cpu()
        self.same_frozen(transfer_model)
        source = self.model("base")
        check_prediction_invariance(self.torch, source, transfer_model, [ds[0], ds[1]])
        print("TRANSFER_VERIFIED", receipt, flush=True)
        del transfer_model, source
        self.torch.cuda.empty_cache()
        for physical in (p for p in (8, 4, 2, 1) if p <= self.args.physical_batch):
            profiles = {}
            model = optimizer = None
            try:
                for arm in DEV_ARMS:
                    model = self.model(arm)
                    optimizer = self.optimizer(model)
                    profiles[arm] = self.train_epoch(model, optimizer, ds, arm, 1, physical, profile=True)
                    self.same_frozen(model)
                    print("PROFILE", arm, physical, profiles[arm]["seconds"], profiles[arm]["peak_allocated_bytes"], flush=True)
                    optimizer = model = None
                    self.torch.cuda.empty_cache()
            except self.torch.cuda.OutOfMemoryError:
                optimizer = model = None
                gc.collect()
                self.torch.cuda.empty_cache()
                if physical == 1:
                    raise
                print("PROFILE_RETRY_PHYSICAL_1", flush=True)
                continue
            write_json(path, dict(physical=physical, arms=profiles, provenance=self.provenance))
            return physical
        raise RuntimeError("No feasible physical batch")

    def benchmark(self):
        ds = self.dataset("teacher_train")
        results = {}
        for physical in (2, 4, 8):
            measured = {}
            model = optimizer = None
            try:
                for arm, epoch in (("neck_kd", 1), ("neck", 2)):
                    model = self.model(arm)
                    optimizer = self.optimizer(model)
                    measured[arm] = self.train_epoch(model, optimizer, ds, arm, epoch, physical, profile=True)
                    model = optimizer = None
                    self.torch.cuda.empty_cache()
            except self.torch.cuda.OutOfMemoryError:
                print("BENCHMARK_OOM", physical, flush=True)
                model = optimizer = None
                gc.collect()
                self.torch.cuda.empty_cache()
                continue
            results[physical] = measured
            print("BENCHMARK", physical, {k: (round(v["seconds"], 3), v["peak_allocated_bytes"])
                                         for k, v in measured.items()}, flush=True)
        if 2 not in results:
            raise RuntimeError("Physical batch 2 reference could not be reproduced")

        def weighted_time(batch):
            phases = results[batch]
            return (phases["neck_kd"]["seconds"] + 3. * phases["neck"]["seconds"]) / 4.

        winner = min(results, key=weighted_time)
        refit = 8
        pilot = 24
        steps = (pilot * 133 + refit * 158) / 8
        projected = (weighted_time(2) - weighted_time(winner)) * steps
        select = winner if winner > 2 and projected > self.args.minimum_savings_seconds else 2
        write_json(self.root / "benchmark.json", dict(batches=results, proposed=winner, chosen=select,
                   estimated_savings_seconds=projected, minimum_savings_seconds=self.args.minimum_savings_seconds,
                   estimated_minimum_pilot_epochs=pilot, estimated_minimum_refit_epochs=refit, provenance=self.provenance))
        print("BENCHMARK_DECISION", select, round(projected, 1), self.args.minimum_savings_seconds, flush=True)

    def fit(self, arm, phase, limit, physical):
        torch = self.torch
        path = self.root / phase / arm / "resume.pth"
        ds = self.dataset("teacher_train" if phase == "pilot" else "train")
        model = self.model(arm)
        optimizer = self.optimizer(model)
        protocol = dict(provenance=self.provenance, arm=arm, phase=phase, limit=limit,
                        physical=physical, ids=digest_ids(ds.ids))
        history = []
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["protocol"] == protocol, f"Incompatible resume file {path}"
            state = {**model.state_dict(), **saved["detection"]}
            model.load_state_dict(state, strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            torch.random.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            random.setstate(saved["python_rng"])
            history = saved["history"]
            del saved, state
        for epoch in range(len(history) + 1, limit + 1):
            print("EPOCH_START", phase, arm, epoch, flush=True)
            stats = self.train_epoch(model, optimizer, ds, arm, epoch, physical)
            self.same_frozen(model)
            if phase == "pilot":
                stats["dev"] = self.compact(self.score(model, "teacher_dev", arm))
            history.append(stats)
            detection = {n: v.detach().cpu() for n, v in model.state_dict().items() if not n.startswith(FROZEN)}
            save_torch(torch, path, dict(protocol=protocol, history=history, detection=detection,
                                        optimizer=optimizer.state_dict(), torch_rng=torch.random.get_rng_state(),
                                        cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate()))
            write_json(path.with_name("history.json"), history)
            print("EPOCH_DONE", phase, arm, epoch, stats["seconds"], stats.get("dev", {}).get("joint", {}).get("mean"), flush=True)
        return model, history

    def run(self):
        physical = self.profile()
        if self.args.profile_only:
            return
        reports = {}
        for arm in DEV_ARMS:
            model, history = self.fit(arm, "pilot", 6, physical)
            reports[arm] = {row["epoch"]: row["dev"] for row in history}
            del model
            self.torch.cuda.empty_cache()
        selection = lock_selection(reports)
        lock_path = self.root / "selection.json"
        lock = dict(**selection, dev=reports, provenance=self.provenance)
        if lock_path.is_file():
            assert read(lock_path) == json.loads(json.dumps(lock)), "Selection differs from the locked result"
        else:
            write_json(lock_path, lock)
        print("SELECTION_LOCKED", selection, flush=True)
        scores = {}
        weights = {}
        self.seed()
        for arm in ("base", *DEV_ARMS):
            if arm == "base":
                model = self.model(arm)
            else:
                model, _ = self.fit(arm, "refit", selection["epoch"], physical)
            self.same_frozen(model)
            checkpoint = self.root / "checkpoints" / f"{arm}.pth"
            if arm != "base":
                save_torch(self.torch, checkpoint, dict(arm=arm, epoch=selection["epoch"],
                           provenance=self.provenance, model={k: v.cpu() for k,v in model.state_dict().items()}))
                weights[arm] = sha(checkpoint)
            scores[arm] = self.score(model, "validation", arm, self.root / "scores" / f"{arm}.jsonl.gz")
            write_json(self.root / "scores" / f"{arm}.json", scores[arm])
            print("FINAL_SCORE", arm, self.compact(scores[arm])["joint"], flush=True)
            del model
            self.torch.cuda.empty_cache()
        baseline = scores["base"]["joint"]
        for key, expected in zip(("macro_f1", "map50", "miou", "mean"), (92.62929, 80.01006, 83.03898, 85.22611), strict=True):
            assert abs(baseline[key] - expected) < .002, (key, baseline[key], expected)
        # A fresh load uses the stock architecture as a template, never the official checkpoint.
        winner = selection["winner"]
        restored = load_deployment(self.root / "checkpoints" / f"{winner}.pth")
        self.same_frozen(restored)
        check_prediction_invariance(self.torch, self.model("base"), restored, [self.dataset("validation")[0]])
        comparison = self.evaluate.paired_report(scores, winner)
        summary = self.root / "transplant_summary.json"
        write_json(summary, dict(selection=selection, provenance=self.provenance, weights=weights,
                                 scores={k: {n: v for n, v in row.items() if n != "instances"}
                                         for k, row in scores.items()}, comparison=comparison,
                                 dual_model_reference=89.60542569, independent_reload_verified=True))
        print("TRANSPLANT_COMPLETE", sha(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "teacher", "split", "dataset", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--physical-batch", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--minimum-savings-seconds", type=int, default=300)
    args = parser.parse_args()
    study = Study(args)
    if args.benchmark_only:
        study.benchmark()
    else:
        study.run()


if __name__ == "__main__":
    main()
