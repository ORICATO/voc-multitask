"""Transfer only the mixed experiment's code and its generated results through the user's browser."""
import base64
import hashlib
import html
import io
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs/联合推理_骨干与任务头混合"
REMOTE = "/workspace/voc_epoch21_verify_20261204/wsp_mix_20261206_v1"
FILES = ("run_mix.py","score_mix.py","assemble_mix.py","report_mix.py","historical_head.pth","cloud_mix.sh")

class Bridge(BaseHTTPRequestHandler):
    def send_html(self, body, code=200):
        data = ('<!doctype html><meta charset=utf-8>'+body).encode()
        self.send_response(code)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/return":
            return self.send_html('<form method="post"><textarea name="packet" aria-label="实验包"></textarea><button>保存混合实验产物</button></form>')
        if self.path not in ("/start","/checks"):
            return self.send_html("无此文件",404)
        checks = self.path == "/checks"
        names = ("split_check.py","split.json","cloud_split.sh") if checks else FILES
        missing=[n for n in names if not (ROOT/n).is_file()]
        if missing:
            return self.send_html("准备中 "+", ".join(missing),503)
        raw=io.BytesIO()
        with zipfile.ZipFile(raw,"w",zipfile.ZIP_DEFLATED) as z:
            for n in names:
                z.write(ROOT/n,n)
        data=raw.getvalue()
        archive = "mixed_checks.zip" if checks else "mixed_source.zip"
        script = "cloud_split.sh >> split.log" if checks else "cloud_mix.sh >> launch.log"
        cmd=(f"mkdir -p {REMOTE} && cd {REMOTE} && printf %s {base64.b64encode(data).decode()} | base64 -d > {archive} "
             f"&& echo '{hashlib.sha256(data).hexdigest()}  {archive}' | sha256sum -c - "
             f"&& unzip -oq {archive} && nohup bash {script} 2>&1 < /dev/null &")
        return self.send_html('<textarea aria-label="混合实验启动命令">'+html.escape(cmd)+'</textarea>')

    def do_POST(self):
        assert self.path == "/return"
        size=int(self.headers.get("Content-Length","0"))
        assert 0 < size < 30_000_000
        packet=urllib.parse.parse_qs(self.rfile.read(size).decode())["packet"][0]
        data=base64.b64decode(packet,validate=True)
        out=ROOT/"CloudStudio_T4"
        out.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert len(z.infolist()) < 100 and z.testzip() is None
            for member in z.infolist():
                p=(out/member.filename).resolve()
                assert p.is_relative_to(out.resolve()) and member.file_size < 30_000_000
                if not member.is_dir():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(z.read(member))
            if "mix_metrics.json" in z.namelist():
                (out/"cloud_mix_brief.zip").write_bytes(data)
        self.send_html("已保存 "+str(len(data))+" 字节，SHA-256 "+hashlib.sha256(data).hexdigest())

if __name__ == "__main__":
    HTTPServer(("127.0.0.1",18764),Bridge).serve_forever()
