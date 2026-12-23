"""Recompute paired statistics from this exact completed external GPU run, on CPU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile


N = {"coco": 5000, "penn": 170}
LIMIT = 35_000
SOURCE = Path(__file__).resolve().parent


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()


def archive(run, directory, state, filename, optional=()):
    log = (directory / "worker.log").read_bytes()[-2000:] if (directory / "worker.log").is_file() else b""
    fixed = ["completion.json", "environment.json", "data/data_integrity.json",
             "coco/scores.csv", "penn/scores.csv"]
    path = run / filename
    temp = path.with_suffix(".partial")
    (directory / "cloud_stats.json").write_bytes(json_bytes(state))
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=9) as z:
        for name in fixed:
            z.write(run / name, name)
        z.writestr("cloud.log", log or b"Postprocessing started. Basic scores are ready.\n")
        z.write(directory / "cloud_stats.json", "cloud_stats.json")
        for name in optional:
            z.write(directory / name, name)
    if temp.stat().st_size > LIMIT:
        raise ValueError(f"{filename} exceeds {LIMIT} bytes")
    with ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(path)
    print("CLOUD_EXTERNAL11_STATS_RECEIPT", path, path.stat().st_size, flush=True)


def wait_done(run):
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        try:
            result = json.loads((run / "completion.json").read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(10)
            continue
        if result.get("cloud_run") != str(run) or set(result["datasets"]) != set(N):
            raise ValueError("Completion belongs to a different run or set of datasets")
        return result
    raise TimeoutError("Main completion.json was not observed within 24 hours")


def do_stats(run, directory):
    result = wait_done(run)
    data = run / "data"
    details = {}
    for section, expected in N.items():
        src = run / section
        info = result["datasets"][section]
        report_raw = (src / "scores.json").read_bytes()
        report = json.loads(report_raw)
        n = report["count"] if section == "coco" else report["images_tested"]
        prediction_hash = report.get("predictions_sha256") or report["prediction_sha256"]
        assert n == expected and info["scores"] == report["scores"]
        assert prediction_hash == info["predictions_sha256"]
        assert hashlib.sha256(report_raw).hexdigest() == info["scores_sha256"]
        details[section] = dict(images=n, predictions_sha256=prediction_hash, scores_sha256=info["scores_sha256"])
    stages = {"label_pixels": "pending", "coco_bootstrap": "pending", "coco_diagnostics": "pending", "penn_bootstrap": "pending"}
    state = dict(cloud_run=str(run), datasets=details, steps=stages, status="basic", seed=20261205, replicates=1000)
    basic = "external11_cloud_basic_stats.zip"
    latest = "external11_cloud_stats.zip"
    archive(run, directory, state, basic)
    shutil.copyfile(run / basic, run / "external11_cloud_stats.temporary")
    (run / "external11_cloud_stats.temporary").replace(run / latest)
    # Keep post-processing writes separate from the main runner's archive walk.
    for section in N:
        dst = directory / section
        dst.mkdir(exist_ok=True)
        files = ["predictions.jsonl", "scores.json", "protocol.json"]
        if section == "coco":
            files.append("per_class.csv")
        for name in files:
            p = dst / name
            if not p.exists():
                os.link(run / section / name, p)
            if not os.path.samefile(run / section / name, p):
                raise ValueError("Postprocessing input differs from active GPU run: " + name)

    optional = ["coco/per_class.csv"]
    cases = [
        ("label_pixels", "audit_labels11.py", ["--annotations", data / "instances_val2017.json",
                                               "--pixel-csv", directory / "target_pixels.csv"], []),
        ("coco_bootstrap", "bootstrap11.py", ["--out", directory / "coco", "--pixels", directory / "target_pixels.csv"],
         ["coco/bootstrap.csv"]),
        ("coco_diagnostics", "contrasts11.py", [directory / "coco"], ["coco/diagnostics.json"]),
        ("penn_bootstrap", "bootstrap11.py", ["--out", directory / "penn", "--penn", data / "PennFudanPed"],
         ["penn/bootstrap.csv"]),
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(run), str(run / "vendor"), str(run / "course"), env.get("PYTHONPATH", "")])
    for stage, script, args, outputs in cases:
        try:
            if stage == "coco_bootstrap" and stages["label_pixels"] != "complete":
                raise ValueError("Independent pixel counts were unavailable")
            print("CLOUD_EXTERNAL11_STATS_STAGE", stage, flush=True)
            subprocess.run([sys.executable, "-u", str(SOURCE / script), *map(str, args)], cwd=run,
                           env=env, check=True, timeout=3600)
            assert all((directory / f).is_file() for f in outputs)
            optional.extend(outputs)
            stages[stage] = "complete"
        except Exception as error:
            traceback.print_exc()
            stages[stage] = "failed: " + str(error)[-500:]
        state["status"] = ("complete" if all(value == "complete" for value in stages.values()) else
                           "partial" if all(value != "pending" for value in stages.values()) else "running")
        archive(run, directory, state, latest, optional)
    print("CLOUD_EXTERNAL11_POSTPROCESS_DONE", state["status"], run / latest, flush=True)


if __name__ == "__main__":
    import fcntl
    run = Path(sys.argv[1]).resolve()
    work = run / "postprocess11"
    work.mkdir(exist_ok=True)
    with (work / "postprocess.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("A statistics process is already waiting or working in this run")
        try:
            do_stats(run, work)
        except Exception:
            traceback.print_exc()
            if (run / "external11_cloud_basic_stats.zip").is_file():
                state = json.loads((work / "cloud_stats.json").read_bytes())
                state.update(status="partial", postprocessing_error=traceback.format_exc()[-800:])
                archive(run, work, state, "external11_cloud_stats.zip")
            raise
