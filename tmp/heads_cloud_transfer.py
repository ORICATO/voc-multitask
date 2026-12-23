"""Loopback handoff for the course browser, limited to this experiment's source and result archive."""
import base64
import hashlib
import html
import io
import sys
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"outputs"/"联合推理_任务头空间权重编辑"
CLOUD="/workspace/voc_epoch21_verify_20261204"
FILES=["run_heads.py","cls_edit.py","det_edit.py","seg_edit.py","export_heads.py","cloud_heads.sh"]

class Handler(BaseHTTPRequestHandler):
    def reply(self,body,status=200):
        data=('<!doctype html><meta charset="utf-8">'+body).encode()
        self.send_response(status)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path in ("/start","/export"):
            selected = (["export_heads.py"] if self.path=="/export" else
                        [n for n in FILES if n!="export_heads.py" or (ROOT/n).is_file()])
            if not all((ROOT/n).is_file() for n in selected):
                return self.reply("源代码准备中",503)
            raw=io.BytesIO()
            with zipfile.ZipFile(raw,"w",zipfile.ZIP_DEFLATED) as z:
                for name in selected:
                    z.write(ROOT/name,name)
            blob=raw.getvalue()
            fname = "head_source.zip" if self.path=="/start" else "export_source.zip"
            tail = ("nohup bash cloud_heads.sh > launch.log 2>&1 < /dev/null &" if self.path=="/start"
                    else "if test -s cloud_head_summary.json; then python export_heads.py; fi")
            cmd=(f"mkdir -p {CLOUD}/wsp_heads_20261206_v1 && cd {CLOUD}/wsp_heads_20261206_v1 "
                 f"&& printf %s {base64.b64encode(blob).decode()} | base64 -d > {fname} "
                 f"&& echo '{hashlib.sha256(blob).hexdigest()}  {fname}' | sha256sum -c - "
                 f"&& unzip -oq {fname} && {tail}")
            return self.reply('<textarea aria-label="云端任务头实验启动命令">'+html.escape(cmd)+'</textarea>')
        if self.path=="/return":
            return self.reply('<form method="post" action="/return"><textarea name="packet" aria-label="云端实验包"></textarea><button>保存任务头结果</button></form>')
        self.reply("没有这个资源",404)
    def do_POST(self):
        assert self.path=="/return"
        n=int(self.headers.get("Content-Length","0"))
        assert 0<n<12_000_000
        body=urllib.parse.parse_qs(self.rfile.read(n).decode())
        data=base64.b64decode(body['packet'][0],validate=True)
        folder=ROOT/"CloudStudio_T4"
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None
            assert len(z.infolist())<120
            for m in z.infolist():
                p=(folder/m.filename).resolve()
                assert p.is_relative_to(folder.resolve()) and m.file_size<15_000_000
                if not m.is_dir():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(z.read(m))
        (folder/"cloud_brief_heads.zip").write_bytes(data)
        self.reply("已保存云端任务头实验包，共 "+str(len(data))+" 字节")
if __name__=="__main__":
    HTTPServer(("127.0.0.1",18763),Handler).serve_forever()
