"""Time 64 completed three-head images under each feasible worker layout."""
import csv
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import tempfile
import time


TASKS = ("classification", "detection", "segmentation")
ORDER = ("detection", "segmentation", "classification")
WARMUP, STEPS, IMAGES = 2, 8, 64


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _smi(query):
    p = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=12, check=True)
    return list(csv.reader(p.stdout.splitlines(), skipinitialspace=True))


def _gpu_rows():
    rows = _smi("--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version")
    return [dict(smi_index=int(idx), uuid=uid, name=name, memory_total_mib=int(total),
                 memory_used_mib=int(used), utilization_pct=int(util), driver_version=driver)
            for idx, uid, name, total, used, util, driver in rows]


def _cpu_info():
    cpu_count = os.cpu_count() or 1
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(cpu_count))
    limits = []
    root = Path("/sys/fs/cgroup")
    if (root/"cpu.max").is_file():
        q, period = (root/"cpu.max").read_text().split()
        if q != "max":
            limits.append(int(q)/int(period))
    for folder in (root/"cpu", root/"cpu,cpuacct"):
        if (folder/"cpu.cfs_quota_us").is_file():
            quota = int((folder/"cpu.cfs_quota_us").read_text())
            if quota > 0:
                limits.append(quota/int((folder/"cpu.cfs_period_us").read_text()))
    effective = max(1, math.floor(min([len(affinity)] + limits)))
    try:
        import psutil
        busy = psutil.cpu_percent(interval=.3, percpu=True)
        busy_pct = statistics.mean(busy[i] for i in affinity if i < len(busy))
        available_ram = psutil.virtual_memory().available
    except ImportError:
        meter = _cpu_meter()
        time.sleep(.3)
        busy_pct = meter()
        available_ram = None
    idle_cores = max(1, min(effective, math.ceil(len(affinity)*(1-(busy_pct or 0.)/100))))
    return dict(logical=cpu_count, affinity=affinity, quota_cores=min(limits) if limits else None,
                effective=effective, busy_pct=busy_pct, usable_idle_cores=idle_cores,
                available_ram_bytes=available_ram)


def _cpu_meter():
    try:
        import psutil
        psutil.cpu_percent()
        return psutil.cpu_percent
    except ImportError:
        pass
    stat = Path("/proc/stat")
    if not stat.is_file():
        return lambda: None
    previous = []
    def read():
        fields = [int(x) for x in stat.read_text().splitlines()[0].split()[1:9]]
        total, idle = sum(fields), sum(fields[3:5])
        usage = None
        if previous and total > previous[0]:
            usage = 100 * (1-(idle-previous[1])/(total-previous[0]))
        previous[:] = total, idle
        return usage
    read()
    return read


def hardware():
    """Resolve visible CUDA ordinals to nvidia-smi UUIDs, including explicit CUDA_VISIBLE_DEVICES."""
    import torch

    gpus = _gpu_rows()
    try:
        apps = _smi("--query-compute-apps=gpu_uuid,pid")
    except (OSError, ValueError, subprocess.SubprocessError):
        apps = []
    by_uuid = {r["uuid"]: r for r in gpus}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = visible.split(",") if visible else []
    selected = []
    for device in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(device)
        uuid = str(getattr(props, "uuid", "")).lower().removeprefix("gpu-")
        hit = next((r for r in gpus if r["uuid"].lower().removeprefix("gpu-") == uuid), None)
        if hit is None and device < len(tokens):
            token = tokens[device].strip()
            hit = next((r for r in gpus if r["uuid"].startswith(token) or str(r["smi_index"]) == token), None)
        if hit is None:
            same_name = [r for r in gpus if r["name"] == props.name]
            if len(same_name) == 1:
                hit = same_name[0]
            elif os.getenv("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and not tokens:
                hit = next((r for r in gpus if r["smi_index"] == device), None)
        if hit is None or any(r["uuid"] == hit["uuid"] for r in selected):
            raise RuntimeError(f"Unable to map logical CUDA {device} unambiguously to nvidia-smi")
        pids = [int(pid) for uid, pid in apps if uid in by_uuid and uid == hit["uuid"] and pid.strip().isdigit()]
        selected.append(dict(hit, device=device, compute_pids=pids,
                             other_active_pids=[pid for pid in pids if pid != os.getpid()]))
    if not selected:
        raise RuntimeError("No visible CUDA GPU for head-training benchmarks")
    # Prefer devices without another compute client. Never add an occupied GPU just to widen a run.
    idle = [r for r in selected if not r["other_active_pids"]]
    ordered = sorted(idle or selected, key=lambda g: (g["utilization_pct"],
                     -(g["memory_total_mib"] - g["memory_used_mib"]), g["device"]))
    cpu = _cpu_info()
    return dict(cpu=cpu, gpus=selected, devices=[g["device"] for g in (ordered if idle else ordered[:1])],
                loader_workers=[n for n in (0, 2, 4) if n < cpu["usable_idle_cores"]],
                cuda_visible_devices=visible, torch_version=str(torch.__version__), torch_cuda=torch.version.cuda)


def choose(resources, samples):
    """Within 3 percent of fastest complete-image throughput, prefer lower peak total GPU memory."""
    valid = [s for s in samples if s.get("status") == "ok" and s["complete_images_per_second"] > 0
             and set(s["devices"]) <= set(resources["devices"])]
    if not valid:
        raise ValueError("No successful benchmark for these devices")
    threshold = .97 * max(s["complete_images_per_second"] for s in valid)
    return min((s for s in valid if s["complete_images_per_second"] >= threshold),
               key=lambda s: (s["peak_memory_mib"], -s["complete_images_per_second"], s["parallel"], s["workers"]))


def _combine(receipts):
    tasks = [head for r in receipts for head in r["active"]]
    if sorted(tasks) != sorted(TASKS) or any(r["timed_images"] != IMAGES for r in receipts):
        raise ValueError("Benchmark requires 64 images completed by each of the three heads exactly once")
    hashes = {r["timed_order_sha256"] for r in receipts if r.get("timed_order_sha256")}
    if len(hashes) > 1:
        raise ValueError("Different timed image orders between head workers")
    intervals = sorted((r["timed_start_unix"], r["timed_end_unix"]) for r in receipts)
    start0 = end = intervals[0][0]
    union = 0.
    for start, finish in intervals:
        if not math.isfinite(start) or not math.isfinite(finish) or finish <= start:
            raise ValueError("Missing or invalid timed Unix interval")
        union += max(0., finish-max(end, start))
        end = max(end, finish)
    envelope = end-start0
    # Count idle gaps in a queued strategy: the requested unit finishes only when all three heads do.
    seconds = receipts[0]["seconds"] if len(receipts) == 1 else envelope
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid synchronized worker duration")
    return dict(timed_images=IMAGES, seconds=seconds, timed_envelope_seconds=envelope,
                timed_union_seconds=union, timed_idle_gap_seconds=max(0., envelope-union),
                complete_images_per_second=IMAGES/seconds, envelope_images_per_second=IMAGES/envelope,
                data_wait_worker_seconds=sum(r["data_wait_seconds"] for r in receipts),
                timed_order_sha256=next(iter(hashes), None))


def _read_receipt(path, requested, active):
    r = json.loads(path.read_text(encoding="utf-8"))
    if r.get("status", "ok") not in {"ok", "complete", "profiled"}:
        raise ValueError(f"Unsuccessful worker receipt: {r.get('status')}: {r.get('error', '')}")
    # The epoch API calls the measured count 'images'.
    r.setdefault("timed_images", r.get("images"))
    active_report = r["active"].split(",") if isinstance(r["active"], str) else r["active"]
    if sorted(active_report) != sorted(active):
        raise ValueError("Worker executed different heads from those requested")
    r["active"] = active_report
    for key, expected in requested.items():
        if int(r[key]) != expected:
            raise ValueError(f"Worker reports {key}={r[key]}, expected {expected}")
    if r["timed_images"] != IMAGES or r["seconds"] <= 0 or r["peak_allocated_bytes"] < 0:
        raise ValueError("Worker reported invalid timed samples, duration or memory")
    return r


def _stop(proc):
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
    except ProcessLookupError:
        pass


def _measure(command, output, resources, spec):
    """One shared worker, or a work queue of three single-head processes on requested device slots."""
    directory = Path(tempfile.mkdtemp(prefix="trial_", dir=output))
    go = directory/"go"
    active_sets = [TASKS] if spec["mode"] == "shared" else [(t,) for t in spec["order"]]
    queued = list(active_sets)
    live, completed, launches = {}, [], []
    selected = {r["smi_index"]: r for r in resources["gpus"] if r["device"] in spec["devices"]}
    measurements, monitor_errors = [], []
    start = time.monotonic()
    next_sample = start
    failure = None
    cpu_percent = _cpu_meter()
    synchronized = False
    try:
        while queued or live:
            for slot, device in enumerate(spec["devices"]):
                if not queued or slot in live:
                    continue
                active = queued.pop(0)
                name = "-".join(active)
                path, log, ready = (directory/f"{name}.{ext}" for ext in ("json", "log", "ready"))
                required = dict(physical=spec["physical"], workers=spec["workers"], device=device,
                                warmup=WARMUP, steps=STEPS)
                args = ["--worker", "profile", "--active", ",".join(active)]
                for key, value in required.items():
                    args += [f"--{key}", str(value)]
                args += ["--receipt", str(path.resolve())]
                env = dict(os.environ, HEAD_PROFILE_READY=str(ready.resolve()), HEAD_PROFILE_GO=str(go.resolve()))
                launched = time.time()
                with log.open("wb") as stream:
                    proc = subprocess.Popen([*command, *args], env=env, stdout=stream, stderr=subprocess.STDOUT,
                                            start_new_session=os.name == "posix")
                item = dict(slot=slot, device=device, active=list(active), launched_unix=launched,
                            pid=proc.pid, log=str(log), receipt=str(path), ready_path=str(ready))
                launches.append(item)
                live[slot] = proc, item, required
            # Start the first wave together after warmup. A queued successor sees the existing release.
            if not go.exists() and all(Path(item["ready_path"]).is_file() or proc.poll() is not None
                                       for proc,item,_ in live.values()):
                synchronized = all(Path(item["ready_path"]).is_file() for _,item,_ in live.values())
                go.touch()
            if time.monotonic() >= next_sample:
                try:
                    rows = [r for r in _gpu_rows() if r["smi_index"] in selected]
                    if len(rows) == len(selected):
                        measurements.append(dict(unix=time.time(), rows=rows, cpu_pct=cpu_percent()))
                except (OSError, subprocess.SubprocessError, ValueError) as err:
                    monitor_errors.append(str(err))
                next_sample = time.monotonic() + .4
            for slot, (proc, item, required) in list(live.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del live[slot]
                item.update(returncode=rc, finished_unix=time.time())
                path = Path(item["receipt"])
                if rc:
                    raise RuntimeError(f"Worker exit {rc}. " + (path.read_text(encoding="utf-8", errors="replace")[-1800:]
                        if path.is_file() else "") + Path(item["log"]).read_text(encoding="utf-8", errors="replace")[-2400:])
                r = _read_receipt(path, required, item["active"])
                completed.append(r)
                item["timing"] = r
            if live:
                time.sleep(.04)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        failure = str(exc)
    finally:
        for proc, item, _ in live.values():
            _stop(proc)
            item.update(returncode=proc.returncode, finished_unix=time.time())
    elapsed = time.monotonic()-start
    result = dict(spec, processes=launches, cold_wall_seconds=elapsed, monitor_errors=monitor_errors)
    if failure:
        lower = failure.lower()
        result.update(status="oom" if any(k in lower for k in ("out of memory", "outofmemory", "oom",
                        "cannot allocate memory", "memoryerror", "bus error", "no space left on device")) else "error",
                      error=failure)
        return result
    result.update(_combine(completed))
    intervals = [(r["timed_start_unix"], r["timed_end_unix"]) for r in completed]
    timed = [m for m in measurements if any(a <= m["unix"] <= b for a,b in intervals)]
    # Device memory above the pre-study baseline, sampled across all occupied devices at the same instant.
    peak = max((sum(max(0, r["memory_used_mib"]-selected[r["smi_index"]]["memory_used_mib"])
                     for r in m["rows"]) for m in measurements), default=0)
    worker_peak = max(r["peak_allocated_bytes"] for r in completed)/2**20
    cpu_reads = [m["cpu_pct"] for m in timed if m["cpu_pct"] is not None]
    result.update(status="ok", peak_memory_mib=max(float(peak), worker_peak),
                  gpu_memory_sample_peak_above_baseline_mib=peak, worker_peak_allocated_mib=worker_peak,
                  cold_images_per_second=IMAGES/elapsed, initial_barrier=synchronized,
                  startup_to_first_timed_seconds=min(a for a,_ in intervals)-min(i["launched_unix"] for i in launches),
                  monitor_samples=len(measurements), timed_monitor_samples=len(timed), gpu={},
                  timed_host_cpu_percent=statistics.mean(cpu_reads) if cpu_reads else None)
    for idx, info in selected.items():
        rows = [r for m in measurements for r in m["rows"] if r["smi_index"] == idx]
        vals = [r["utilization_pct"] for m in timed for r in m["rows"] if r["smi_index"] == idx]
        result["gpu"][str(info["device"])] = dict(smi_index=idx,
                peak_used_mib=max((r["memory_used_mib"] for r in rows), default=None),
                mean_timed_utilization_pct=statistics.mean(vals) if vals else None)
    return result


def profile(worker_command, output_dir):
    """Benchmark worker configurations and atomically publish the measured winner."""
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    trial_dir = root/"profile_trials"
    trial_dir.mkdir(exist_ok=True)
    resources = hardware()
    samples = []
    report = dict(status="profiling", hardware=resources, samples=samples, warmup=WARMUP,
                  steps=STEPS, effective_batch=8, images_per_head=IMAGES,
                  selection="Within 3% of best complete three-head throughput, select lower peak GPU memory. "
                  "Independent elapsed time spans the first timed start through the last timed finish, "
                  "including queue gaps. Cold wall also includes initial startup, warmup and final shutdown.")
    def run(mode, physical, workers, devices):
        spec = dict(mode=mode, physical=physical, workers=workers, parallel=len(devices),
                    devices=list(devices), order=list(ORDER))
        result = _measure(worker_command, trial_dir, resources, spec)
        samples.append(result)
        _save(root/"profile_progress.json", report)
        print("HEAD_PROFILE", mode, physical, workers, devices, result["status"],
              result.get("complete_images_per_second", result.get("error")), flush=True)
        if result["status"] == "error":
            raise RuntimeError(f"Invalid benchmark worker: {result['error']}")
    devices = resources["devices"]
    try:
        for physical in (2, 4, 8):
            for workers in resources["loader_workers"]:
                run("shared", physical, workers, devices[:1])
        if not any(s["status"] == "ok" for s in samples):
            for workers in resources["loader_workers"]:
                run("shared", 1, workers, devices[:1])
        shared = choose(resources, samples)
        layouts = [[devices[0]]*n for n in (1, 2, 3)]
        if len(devices) >= 2:
            layouts += [devices[:2], [devices[i % len(devices)] for i in range(3)]]
        for slots in layouts:
            run("independent", shared["physical"], shared["workers"], slots)
        best = choose(resources, samples)
        report.update(status="complete", chosen={k: best[k] for k in
                      ("mode", "physical", "workers", "parallel", "devices", "order")})
    except Exception as exc:
        report.update(status="error", error=str(exc))
        _save(root/"profile_progress.json", report)
        raise
    _save(root/"profile.json", report)
    _save(root/"profile_progress.json", report)
    return report
