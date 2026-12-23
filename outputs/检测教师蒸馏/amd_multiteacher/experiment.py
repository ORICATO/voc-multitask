"""Prepare and run the complete single-GPU Radeon Cloud VOC experiment."""

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile


SOURCE = Path(__file__).resolve().parent
GIB = 2 ** 30
JOBS = ("E21-GT", "E21-KD", "Best-GT", "Best-KD", "Init-GT", "Init-KD")
RULE = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}
SPLIT_SHA = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
DATA_SHA = "343806417e76c86ae1abb78cca56e1a071d319cdf8c88eddd070cf0c5e98a43f"
RULE_SHA = "3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b"
WEIGHTS = {
    "E21.pth": "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f",
    "Best.pth": "1dc6c9b07a2784fcdf3f0bc6e7292ef8e107f06bf06ad711bd3534408cd36ed8",
    "model.safetensors": "3b04d2fd7f5268b706210542bd6b6833ad75d6a5e4612a1ae34e8414dbd50b81",
    "yolo26l.pt": "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
}


def balanced_workers(cores, lanes):
    return max(0, min(6, (cores - 2) // lanes - 1))


def pick_fastest(samples):
    viable = [sample for sample in samples if sample["safe"]]
    if not viable:
        raise RuntimeError("No compatible workload configuration passed the GPU profiles")
    shortest = min(sample["wall"] for sample in viable)
    return min((sample for sample in viable if sample["wall"] <= shortest * 1.04),
               key=lambda sample: (sample["lanes"], sample["wall"]))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def place(source, target, digest):
    if target.is_file() and sha(target) == digest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    with temp.open("wb") as stream:
        shutil.copyfileobj(source, stream, length=4 * 1024 ** 2)
    require(sha(temp) == digest, f"Uploaded input SHA-256 differs: {target.name}")
    temp.replace(target)


def check_dataset(data, split):
    checks = {"trainval_images": ".jpg", "trainval_segmentations": ".png", "trainval_annotations": ".xml"}
    train, val = split["train"], split["validation"]
    teacher_train, teacher_dev = split["teacher_train"], split["teacher_dev"]
    ids = set(train + val)
    require((len(train), len(val), len(ids), len(teacher_train), len(teacher_dev)) == (1258, 315, 1573, 1058, 200),
            "Incorrect VOC partition sizes")
    require(set(teacher_train).isdisjoint(teacher_dev) and set(teacher_train + teacher_dev) == set(train),
            "Invalid teacher development partition")
    require(set((data / "split_trainval.txt").read_text().split()) == ids, "Dataset split ID membership differs")
    for domain, extension in checks.items():
        files = {path.stem for path in (data / "trainval" / domain).glob("*" + extension)}
        require(files == ids, f"VOC {domain} IDs differ")
    classification = (data / "trainval" / "trainval_classification").glob("*.txt")
    require(len(list(classification)) == 20, "Expected 20 VOC classification target lists")


def prepare(root):
    incoming, assets, data = root / "incoming", root / "assets", root / "data/VOCdataset"
    split_path = assets / "split.json"
    with (incoming / "split.json").open("rb") as handle:
        place(handle, split_path, SPLIT_SHA)
    tar_path = incoming / "voc_trainval.tar"
    require(sha(tar_path) == DATA_SHA, "VOC upload archive checksum differs")
    verified = data / ".complete.json"
    if not verified.exists():
        data.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as packed:
            for entry in packed.getmembers():
                path = Path(entry.name)
                require(path.parts and path.parts[0] in ("trainval", "split_trainval.txt") and
                        not path.is_absolute() and ".." not in path.parts and (entry.isfile() or entry.isdir()),
                        f"Unexpected member in VOC archive: {entry.name}")
            packed.extractall(data, filter="data")
        check_dataset(data, read(split_path))
        write(verified, {"archive_sha256": DATA_SHA, "split_sha256": SPLIT_SHA})
    for archive_name, entries in (
        ("weights.zip", {"weights/best_epoch21_model.pth": "E21.pth", "weights/model.safetensors": "model.safetensors"}),
        ("最优模型权重_第21轮_综合85.4258.zip", {"epoch21_best_joint.pth": "Best.pth"}),
    ):
        with zipfile.ZipFile(incoming / archive_name) as archive:
            for entry, name in entries.items():
                with archive.open(entry) as handle:
                    place(handle, assets / name, WEIGHTS[name])
    with (incoming / "yolo26l.pt").open("rb") as handle:
        place(handle, assets / "yolo26l.pt", WEIGHTS["yolo26l.pt"])
    write(assets / "inputs.json", {"data": DATA_SHA, "split": SPLIT_SHA, "weights": WEIGHTS})


def available_cpu():
    cores = len(os.sched_getaffinity(0))
    path = Path("/sys/fs/cgroup/cpu.max")
    if path.exists():
        quota, period = path.read_text().split()
        if quota != "max":
            cores = min(cores, max(1, int(quota) // int(period)))
    return cores


def host_free_bytes():
    available = None
    with Path("/proc/meminfo").open() as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    limit, current = Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")
    if limit.exists() and current.exists() and limit.read_text().strip() != "max":
        headroom = int(limit.read_text()) - int(current.read_text())
        available = min(available, headroom) if available is not None else headroom
    return available


@dataclass(frozen=True)
class Fixture:
    name: str
    entry: str
    args: tuple
    effective: int


class Experiment:
    def __init__(self, root):
        import torch

        self.root, self.torch = root, torch
        self.output = root / "runs"
        self.data = root / "data/VOCdataset"
        self.assets = root / "assets"
        self.split = self.assets / "split.json"
        self.cache = root / "cache"
        self.output.mkdir(exist_ok=True, parents=True)
        self.config = self.output / "schedule.json"
        self.state = self.output / "status.json"
        require(torch.version.hip and torch.cuda.is_available(), "ROCm GPU unavailable")
        self.cores = available_cpu()
        self.bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        self.precisions = ("bf16", "fp16") if self.bf16 else ("fp16",)
        self.env = os.environ.copy()
        self.env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                        PYTHONUNBUFFERED="1", YOLO_AUTOINSTALL="false")
        free, total = torch.cuda.mem_get_info()
        self.reserve = max(2 * GIB, int(total * 0.075))
        self.resolved = read(self.config) if self.config.is_file() else {}
        self.publish("checking", gpu=torch.cuda.get_device_name(0), gpu_bytes=total, gpu_free_bytes=free,
                     host_free_bytes=host_free_bytes(), cpus=self.cores, hip=torch.version.hip,
                     torch=torch.__version__, native_bf16=self.bf16)

    def publish(self, phase, **values):
        write(self.state, dict(phase=phase, updated_unix=time.time(), **values))
        print(phase, json.dumps(values, ensure_ascii=False, default=str), flush=True)

    def common(self):
        return ("--data-root", str(self.data), "--split", str(self.split))

    def teacher_jobs(self):
        shared = ("train", *self.common())
        pretrained = str(self.assets / "model.safetensors")
        return [
            Fixture("cls", "teachers.py", (*shared, "--task", "cls", "--pretrained", pretrained), 16),
            Fixture("seg", "teachers.py", (*shared, "--task", "seg", "--pretrained", pretrained), 8),
            Fixture("det", "det_teacher.py", (*shared, "--pretrained", str(self.assets / "yolo26l.pt")), 16),
        ]

    def initialize(self):
        from backbone import build_backbone
        from model import MultiTaskModel
        from voc_heads import MultiTaskHeads

        expected = self.assets / "Init.pth"
        metadata = self.assets / "Init.json"
        if expected.exists() and metadata.exists():
            require(sha(expected) == read(metadata)["sha256"], "Init checkpoint checksum mismatch")
            return
        self.torch.manual_seed(42)
        model = MultiTaskModel(build_backbone(self.assets / "model.safetensors", pretrained=True), MultiTaskHeads())
        temporary = expected.with_suffix(".partial")
        src = self.torch.load(self.assets / "E21.pth", weights_only=True, map_location="cpu")
        self.torch.save({"format": src.get("format", "multitask_voc"), "model": model.state_dict(),
                         "epoch": 0, "args": src["args"], "joint_recipe": RULE}, temporary)
        temporary.replace(expected)
        write(metadata, {"seed": 42, "pretrained_sha256": WEIGHTS["model.safetensors"], "sha256": sha(expected)})

    def student_jobs(self):
        jobs = []
        for name in JOBS:
            start, arm = name.split("-")
            args = ("train", *self.common(), "--start", start, "--arm", arm,
                    "--checkpoint", str(self.assets / (start + ".pth")), "--cache-dir", str(self.cache),
                    "--kd-config", str(self.output / "kd_config.json"))
            jobs.append(Fixture(name, "student_full.py", args, 16))
        return jobs

    def argv(self, job, config, out):
        return [sys.executable, "-u", str(SOURCE / job.entry), *job.args, "--out", str(out),
                "--batch", str(config["batch"]), "--workers", str(config["workers"]),
                "--precision", config["precision"]]

    def launch(self, argv, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab", buffering=0) as handle:
            return subprocess.Popen(argv, cwd=SOURCE, env=self.env, stdout=handle, stderr=subprocess.STDOUT,
                                    start_new_session=True)

    @staticmethod
    def stop(procs):
        for process in procs:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        for process in procs:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)

    def profile_wave(self, jobs, configs, sid):
        directory = self.output / "profiles" / sid
        directory.mkdir(parents=True, exist_ok=True)
        barrier = directory / "barrier"
        barrier.mkdir()
        (barrier / "start.go").touch()
        ready = []
        procs = []
        minimum_free = self.torch.cuda.mem_get_info()[0]
        minimum_ram = host_free_bytes()
        try:
            for job in jobs:
                args = self.argv(job, configs[job.name], directory / job.name)
                if job.entry == "det_teacher.py":
                    args += ["--profile-steps", "6", "--profile-warmup", "2",
                             "--profile-barrier", str(barrier)]
                else:
                    flag = barrier / (job.name + ".ready")
                    ready.append(flag)
                    args += ["--profile-steps", "24" if job.entry == "student_full.py" else "12",
                             "--profile-ready", str(flag), "--profile-go", str(barrier / "timed.go")]
                proc = self.launch(args, directory / (job.name + ".log"))
                procs.append(proc)
                if job.entry == "det_teacher.py":
                    ready.append(barrier / f"timed.{proc.pid}.ready")
            started = None
            limit = time.monotonic() + 900
            while time.monotonic() < limit and any(p.poll() is None for p in procs):
                minimum_free = min(minimum_free, self.torch.cuda.mem_get_info()[0])
                ram = host_free_bytes()
                if ram is not None:
                    minimum_ram = min(minimum_ram, ram) if minimum_ram is not None else ram
                if any(p.poll() not in (0, None) for p in procs):
                    break
                if started is None and all(path.exists() for path in ready):
                    started = time.monotonic()
                    limit = max(limit, started + (900 if any(job.name == "det" for job in jobs) else 300))
                    (barrier / "timed.go").touch()
                time.sleep(0.25)
            safe = bool(started and all(p.poll() == 0 for p in procs)
                        and minimum_free >= self.reserve
                        and (minimum_ram is None or minimum_ram >= 3 * GIB))
            wall = time.monotonic() - started if started else None
            stats = {}
            for job in jobs:
                path = directory / job.name / "profile.json"
                if path.exists():
                    stats[job.name] = read(path)
            safe = safe and len(stats) == len(jobs) and all(
                not item.get("skipped_steps", item.get("skipped_updates", 0)) for item in stats.values())
            result = dict(wall=wall, safe=safe, min_free=minimum_free, min_ram=minimum_ram, profiles=stats,
                          jobs=[job.name for job in jobs], configs=configs)
            write(directory / "wave.json", result)
            return result
        finally:
            self.stop(procs)
            self.torch.cuda.empty_cache()

    def schedule(self, name, jobs, shared):
        if name in self.resolved:
            return self.resolved[name]
        self.publish(f"profiling_{name}")
        stamp = str(time.time_ns())
        comparisons = []
        single = {}
        representatives = [jobs[-1]] if shared else jobs
        for job in representatives:
            rows = []
            if name == "teachers" and job.name in ("cls", "seg"):
                previous = [read(path) for path in (self.output / "profiles").glob("teachers-*-solo-*/wave.json")]
                previous = [row for row in previous if row.get("safe") and row.get("jobs") == [job.name]]
                if previous:
                    best = min(previous, key=lambda row: row["wall"])
                    single[job.name] = best["configs"][job.name]
                    continue
            for precision in (*self.precisions, "fp32"):
                for batch in (min(16, job.effective), 8, 4):
                    if batch > job.effective or any(r["batch"] == batch and r["precision"] == precision for r in rows):
                        continue
                    cfg = dict(batch=batch, workers=balanced_workers(self.cores, 1), precision=precision)
                    result = self.profile_wave([job], {job.name: cfg}, f"{name}-{stamp}-solo-{len(comparisons)}")
                    rows.append(dict(**cfg, **result))
                    comparisons.append(result)
                if precision == self.precisions[-1] and any(row["safe"] for row in rows):
                    break
            usable = [row for row in rows if row["safe"]]
            require(usable, f"No safe profile for {job.name}")
            winner = min(usable, key=lambda row: row["wall"])
            single[job.name] = {key: winner[key] for key in ("batch", "worker" + "s", "precision")}
        if shared:
            single = {job.name: dict(single[jobs[-1].name]) for job in jobs}

        layouts = []
        for lanes in range(1, len(jobs) + 1):
            configs = {job.name: dict(single[job.name], workers=balanced_workers(self.cores, lanes)) for job in jobs}
            totals = []
            good = True
            for repetition in range(2):
                results = [self.profile_wave(jobs[offset:offset + lanes], configs,
                                             f"{name}-{stamp}-lanes{lanes}-r{repetition}-w{offset}")
                           for offset in range(0, len(jobs), lanes)]
                good = all(result["safe"] for result in results)
                if not good:
                    break
                totals.append(sum(result["wall"] for result in results))
            layouts.append(dict(lanes=lanes, wall=sum(totals) / len(totals) if totals else None,
                                safe=good, configs=configs, repeats=totals))
            if not good:
                break
            if lanes >= 3 and layouts[-1]["wall"] >= layouts[-2]["wall"] * 0.98:
                break
        chosen = pick_fastest(layouts)
        self.resolved[name] = {"chosen": chosen, "layouts": layouts}
        write(self.config, self.resolved)
        self.publish(f"{name}_schedule_locked", **chosen)
        return self.resolved[name]

    def fit(self, stage, jobs, settings):
        base = self.output / stage
        chosen = settings["chosen"]
        lanes = chosen["lanes"]
        configs = chosen["configs"]
        while True:
            waiting = [job for job in jobs if not (base / job.name / "manifest.json").is_file()]
            if not waiting:
                return
            live = {}
            failed = None
            try:
                while waiting or live:
                    while waiting and len(live) < lanes and failed is None:
                        job = waiting.pop(0)
                        proc = self.launch(self.argv(job, configs[job.name], base / job.name),
                                           self.output / "logs" / (job.name + ".log"))
                        live[proc] = job
                        self.publish(f"training_{stage}", running=[item.name for item in live.values()],
                                     waiting=[item.name for item in waiting])
                    for process, job in list(live.items()):
                        result = process.poll()
                        if result is None:
                            continue
                        del live[process]
                        if result != 0 or not (base / job.name / "manifest.json").is_file():
                            failed = job
                            break
                    if failed:
                        break
                    time.sleep(2)
            finally:
                self.stop(list(live))
            if not failed:
                return
            log = self.output / "logs" / (failed.name + ".log")
            tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
            if lanes > 1 and ("out of memory" in tail.lower() or "oom" in tail.lower()):
                lanes -= 1
                self.publish(f"{stage}_concurrency_reduced", lanes=lanes, cause=failed.name)
                continue
            raise RuntimeError(f"{failed.name} failed: {tail[-1200:]}")

    def call(self, name, args):
        self.publish(name)
        process = self.launch([sys.executable, "-u", str(SOURCE / args[0]), *args[1:]],
                              self.output / "logs" / (name + ".log"))
        with contextlib.ExitStack() as stack:
            stack.callback(self.stop, [process])
            if process.wait():
                log = self.output / "logs" / (name + ".log")
                raise RuntimeError(f"{name} failed: {log.read_text(encoding='utf-8', errors='replace')[-1600:]}")

    def run(self):
        require((self.assets / "inputs.json").is_file(), "Verified inputs have not been prepared")
        require(sha(Path(os.environ["VOC_PROJECT"]) / "三任务综合优化_单次前向" / "overall_rules.py") == RULE_SHA,
                "Joint inference rules do not match the fixed course implementation")
        self.initialize()
        if not (self.output / "smoke/smoke.json").is_file():
            self.call("evaluation_smoke", ["evaluate_full.py", *self.common(),
                      "--out", str(self.output / "smoke"), "--smoke-checkpoint", str(self.assets / "E21.pth"),
                      "--limit", "4"])
        teachers = self.teacher_jobs()
        teacher_settings = self.schedule("teachers", teachers, shared=False)
        self.fit("teachers", teachers, teacher_settings)
        for job in teachers:
            out = self.cache / job.name
            if (out / "manifest.json").is_file():
                continue
            arguments = ["--task", job.name] if job.name != "det" else []
            weight = self.output / "teachers" / job.name / ("teacher.pt" if job.name == "det" else "teacher.pth")
            batch = teacher_settings["chosen"]["configs"][job.name]["batch"]
            self.call("cache_" + job.name, [job.entry, "cache", *self.common(), *arguments, "--teacher",
                      str(weight), "--out", str(out), "--batch", str(min(16, batch * 2)), "--workers",
                      str(balanced_workers(self.cores, 1))])
        students = self.student_jobs()
        if not (self.output / "kd_config.json").is_file():
            reference = students[1]
            self.call("calibrate", self.argv(Fixture(reference.name, reference.entry,
                     ("calibrate", *reference.args[1:]), reference.effective),
                     dict(batch=4, workers=balanced_workers(self.cores, 1), precision="fp32"),
                     self.output / "calibration")[2:])
        student_settings = self.schedule("students", students, shared=True)
        self.fit("students", students, student_settings)
        self.call("evaluation", ["evaluate_full.py", *self.common(), "--runs", str(self.output / "students"),
                                "--out", str(self.output / "evaluation")])
        require((self.output / "evaluation/summary.json").is_file(), "Evaluation summary missing")
        self.publish("complete", settings=str(self.config), output=str(self.output / "evaluation"))


def main():
    from fcntl import flock, LOCK_EX, LOCK_NB

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--root", type=Path, default=Path("/workspace/voc_multiteacher"))
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / "experiment.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.stage == "prepare":
            prepare(root)
        else:
            experiment = Experiment(root)
            try:
                experiment.run()
            except Exception as error:
                experiment.publish("failed", error=str(error), exception=type(error).__name__)
                raise


if __name__ == "__main__":
    main()
