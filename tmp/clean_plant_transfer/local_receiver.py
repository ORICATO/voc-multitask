import argparse
import base64
import binascii
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zipfile import BadZipFile, ZipFile


PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>接收实验 ZIP</title><style>body{font:17px system-ui;max-width:48rem;margin:3rem auto}
textarea{display:block;width:100%;margin:.6rem 0}button{padding:.5rem 1rem;margin-right:.5rem}
output{display:block;margin:1rem 0;overflow-wrap:anywhere;white-space:pre-wrap}</style>
<h1>接收实验 ZIP</h1><p>可以一次粘贴完整 Base64，也可以按顺序暂存多个片段，再保存。压缩包上限为 32 MiB。</p>
<label for="payload">ZIP 的 Base64 文本或片段</label><textarea id="payload" rows="8" spellcheck="false"></textarea>
<button id="append" type="button">暂存此片段</button><button id="save" type="button">校验并保存 ZIP</button>
<output id="status" aria-live="polite"></output><script>
const input=document.querySelector('#payload'), statusEl=document.querySelector('#status'),
 append=document.querySelector('#append'), save=document.querySelector('#save');
let parts=[], stored=0;
append.onclick=()=>{const s=input.value.replace(/\s/g,'');if(!s)return;
 parts.push(s);stored+=s.length;input.value='';statusEl.textContent='已暂存 '+parts.length+' 个片段，共 '+stored+' 个字符';input.focus()};
save.onclick=async()=>{append.disabled=save.disabled=true;
 try{const data=parts.join('')+input.value.replace(/\s/g,'');
 if(data.length>44739244)throw Error('超过 32 MiB 限额');
 statusEl.textContent='正在校验并保存';
 const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'text/plain;charset=UTF-8'},body:data});
 const j=await r.json();if(!r.ok)throw Error(j.error);
 statusEl.textContent='已保存 '+j.bytes+' 字节，'+j.entries+' 个 ZIP 条目。SHA-256 '+j.sha256;
 parts=[];stored=0;input.value='';
 }catch(e){statusEl.textContent='保存失败。'+e.message}finally{append.disabled=save.disabled=false}};
</script></html>"""

LIMIT = 32 * 1024**2
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def send_body(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, code, result):
        self.send_body(code, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/" and self.headers.get("Host") == self.server.local_host:
            self.send_body(200, PAGE.encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if (self.path != "/save" or self.headers.get("Host") != self.server.local_host
                or self.headers.get("Origin") != "http://" + self.server.local_host):
            return self.json(403, {"error":"请求来源不匹配"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= ((LIMIT + 2) // 3) * 4:
                raise ValueError("Base64 为空或超过限制")
            data = base64.b64decode(self.rfile.read(n), validate=True)
            if len(data) > LIMIT:
                raise ValueError("ZIP 超过 32 MiB")
            with ZipFile(io.BytesIO(data)) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise ValueError("ZIP CRC 校验失败")
                entries = len(archive.infolist())
            digest = hashlib.sha256(data).hexdigest()
            path = self.server.destination
            with LOCK:
                if path.exists():
                    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        return self.json(409, {"error":"目标文件已存在且内容不同"})
                else:
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
                        temp = Path(t.name)
                        t.write(data)
                    try:
                        os.link(temp, path)
                    finally:
                        temp.unlink(missing_ok=True)
            self.json(200, {"bytes":len(data),"entries":entries,"sha256":digest})
        except (ValueError, BadZipFile, EOFError, RuntimeError, binascii.Error, OSError) as exc:
            self.json(400, {"error":str(exc)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18745)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("clean_plant3_results.zip"))
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.destination = args.output.resolve()
        server.local_host = "127.0.0.1:" + str(server.server_port)
        server.serve_forever()
