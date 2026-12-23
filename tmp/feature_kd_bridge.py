"""Loopback-only source handoff into the course browser."""

import base64
import hashlib
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1] / "outputs/检测教师蒸馏/yolo26_feature_kd"
REMOTE = "/workspace/voc_epoch21_verify_20261204/yolo26_feature_kd_20261207"
FILES = (
    "feature_cache.py", "train_feature.py", "evaluate_feature.py", "run_feature.py",
    "cloud_yolo26_feature_kd.sh", "test_feature_cache.py", "test_train_feature.py",
    "test_evaluate_feature.py", "test_run_feature.py", "README.md",
)


def command():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.writestr(name, (ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    packet = buffer.getvalue()
    digest = hashlib.sha256(packet).hexdigest()
    encoded = base64.b64encode(packet).decode("ascii")
    return (
        f"mkdir -p {REMOTE} && cd {REMOTE} && "
        f"printf %s '{encoded}' | base64 -d > feature_kd_source.zip.partial && "
        f"printf '%s  %s\\n' {digest} feature_kd_source.zip.partial | sha256sum -c - && "
        "mv feature_kd_source.zip.partial feature_kd_source.zip && unzip -oq feature_kd_source.zip && "
        "bash -n cloud_yolo26_feature_kd.sh && "
        "nohup bash cloud_yolo26_feature_kd.sh >> feature_kd.log 2>&1 < /dev/null &"
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/start":
            self.send_error(404)
            return
        markup = '<!doctype html><meta charset="utf-8"><title>T4 source handoff</title>'
        markup += '<textarea aria-label="Cloud Studio launch command" readonly>'
        markup += html.escape(command()) + '</textarea>'
        data = markup.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 18766), Handler).serve_forever()
