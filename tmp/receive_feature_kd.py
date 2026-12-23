"""Receive the verified Cloud Studio result archive through a local browser form."""

import base64
import hashlib
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PurePosixPath
import tarfile
from urllib.parse import parse_qs


ROOT = Path(__file__).resolve().parents[1] / "outputs/检测教师蒸馏/CloudStudio_T4/YOLO26l检测特征蒸馏"
PARTS = 32
PAGE = ('<!doctype html><meta charset="utf-8"><title>Import Cloud Studio results</title><form method="post">'
        + ''.join(f'<label>分片 {i + 1}<textarea name="packet{i}"></textarea></label>' for i in range(PARTS))
        + '<button>校验并保存</button></form>')


def save_packet(packet):
    data = base64.b64decode("".join(packet.split()), validate=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        names = {m.name for m in members}
        required = {"run/completion.json", "run/实验结论.md", "run/checkpoint_sha256.txt"}
        if not required <= names or len(names) != len(members) or sum(m.size for m in members) > 40_000_000:
            raise ValueError("Unexpected archive members")
        for item in members:
            path = PurePosixPath(item.name)
            if (path.is_absolute() or ".." in path.parts or "\\" in item.name or ":" in item.name
                    or not (item.isfile() or item.isdir())
                    or not (path.parts[0] == "run" or item.name in {"feature_kd_source.zip", "feature_kd.log"})):
                raise ValueError(f"Unexpected member {item.name}")
            if not (ROOT / item.name).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f"Unsafe destination for {item.name}")
        ROOT.mkdir(parents=True, exist_ok=True)
        archive.extractall(ROOT, filter="data")
        (ROOT / "feature_kd_results.tar.gz").write_bytes(data)
    return len(data), hashlib.sha256(data).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, status=200):
        blob = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self):
        self.reply(PAGE)

    def do_POST(self):
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length < 25_000_000:
                raise ValueError("Invalid archive length")
            fields = parse_qs(self.rfile.read(length).decode("ascii"))
            packet = ''.join(fields.get(f"packet{i}", [''])[0] for i in range(PARTS))
            size, digest = save_packet(packet)
        except (KeyError, ValueError, tarfile.TarError) as error:
            self.reply(f"Invalid archive: {error}", 400)
            return
        self.reply(f"Saved {size} bytes. SHA-256 {digest}")


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 18768), Handler).serve_forever()
