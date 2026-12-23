"""Transfer the experiment source through the local browser clipboard."""

import base64
import hashlib
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
from pathlib import Path
import zipfile


WORK = Path(__file__).resolve().parents[1]
TOP = WORK / "outputs/检测教师蒸馏"
SOURCE = TOP / "yolo26_e21_transplant"
REMOTE = "/workspace/voc_epoch21_verify_20261204/yolo26_e21_transplant_20261208"


def command(mode):
    if mode in ("parallel", "finalize"):
        filename = "parallel_train.py" if mode == "parallel" else "check_deployment.py"
        data = (SOURCE / filename).read_bytes().replace(b"\r\n", b"\n")
        encoded = base64.b64encode(data).decode("ascii")
        digest = hashlib.sha256(data).hexdigest()
        root = str(Path(REMOTE).parent).replace('\\', '/')
        if mode == "parallel":
            run = "flock -n run/parallel.lock python -u parallel_train.py >> parallel.log"
        else:
            run = ("flock -n run/replay.lock timeout 7200 bash -c '"
                   "until test -s run/transplant_summary.json; do sleep 15; done; "
                   "python -u check_deployment.py --run run --dataset /workspace/test_3/VOCdataset "
                   f"--split {root}/det_teacher_pilot_v1/run/split.json' >> deployment_replay.log")
        return (f"cd {REMOTE} && printf %s '{encoded}' | base64 -d > {filename}.partial && "
                f"printf '%s  %s\\n' {digest} {filename}.partial | sha256sum -c - && "
                f"mv {filename}.partial {filename} && "
                f"(nohup env VOC_PROJECT='{root}/wsp_backbone_20261206_v1/project' VOC_BASE='{root}/best_epoch21_model.pth' "
                f"VOC_PILOT='{root}/det_teacher_pilot_v1' VOC_YOLO_SITE='/workspace/voc_lab4/.venv/lib/python3.11/site-packages' "
                f"PYTHONPATH='{REMOTE}:{root}/det_teacher_pilot_v1:{root}/baseline_deps:{root}/_train/vendor:{root}/wsp_backbone_20261206_v1' "
                "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 "
                f"{run} 2>&1 < /dev/null &)")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as package:
        paths = {p.name: p for p in [*SOURCE.glob("*.py"), *SOURCE.glob("*.sh")]}
        paths["selective_student.py"] = TOP / "selective/student.py"
        for name, path in paths.items():
            package.writestr(name, path.read_bytes().replace(b"\r\n", b"\n"))
    packet = stream.getvalue()
    digest = hashlib.sha256(packet).hexdigest()
    encoded = base64.b64encode(packet).decode("ascii")
    location = f"{REMOTE}_batches" if mode == "accelerate" else REMOTE
    script = "cloud_accelerate.sh" if mode == "accelerate" else "cloud_transplant.sh"
    extra = " --profile-only" if mode == "profile" else ""
    return (
        f"mkdir -p {location} && cd {location} && "
        f"printf %s '{encoded}' | base64 -d > source.zip.partial && "
        f"printf '%s  %s\\n' {digest} source.zip.partial | sha256sum -c - && "
        "mv source.zip.partial source.zip && unzip -oq source.zip && "
        f"bash -n {script} && "
        f"(nohup bash {script}{extra} >> transplant.log 2>&1 < /dev/null &)"
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        mode = self.path.removeprefix("/")
        if mode not in ("start", "profile", "accelerate", "parallel", "finalize"):
            self.send_error(404)
            return
        data = ('<!doctype html><meta charset="utf-8"><title>E21 transplant</title>'
                '<textarea aria-label="Cloud Studio launch command" readonly>'
                + escape(command(mode)) + '</textarea>').encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 18767), Handler).serve_forever()
