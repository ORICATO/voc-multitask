"""One loopback-only browser handoff for the CloudStudio experiment source."""

import base64
import hashlib
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
from pathlib import Path
import zipfile


WORK = Path(__file__).resolve().parents[1]
SOURCE = WORK / 'outputs/三任务头独立续训'
SCORE = WORK / 'outputs/联合推理_骨干与任务头混合/score_mix.py'
REMOTE = '/workspace/voc_epoch21_verify_20261204/e21_head_matrix_20261208'


def command(mode):
    joint = mode.endswith('_joint')
    remote = '/workspace/voc_epoch21_verify_20261204/e21_joint30_20261208' if joint else REMOTE
    script, log = ('cloud_joint30.sh','joint30.log') if joint else ('cloud_study.sh','study.log')
    if mode.startswith('resume'):
        return f"cd {remote} && (nohup bash {script} >> {log} 2>&1 < /dev/null &)"
    stream = io.BytesIO()
    paths = (*SOURCE.glob('*.py'), *SOURCE.glob('*.sh'), SCORE)
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.writestr(path.name, path.read_bytes().replace(b'\r\n',b'\n'))
    packet = stream.getvalue()
    digest = hashlib.sha256(packet).hexdigest()
    src = base64.b64encode(packet).decode('ascii')
    return (f"mkdir -p {remote} && cd {remote} && printf %s '{src}' | base64 -d > source.zip.partial && "
            f"printf '%s  %s\\n' {digest} source.zip.partial | sha256sum -c - && "
            f"mv source.zip.partial source.zip && unzip -oq source.zip && bash -n {script} && "
            f"(nohup bash {script} >> {log} 2>&1 < /dev/null &)")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        mode = self.path.removeprefix('/')
        if mode not in ('start','resume','start_joint','resume_joint'):
            self.send_error(404)
            return
        data = ('<!doctype html><meta charset="utf-8"><title>E21 head matrix</title>'
                '<textarea aria-label="Cloud Studio launch command" readonly>' + escape(command(mode))
                + '</textarea>').encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == '__main__':
    HTTPServer(('127.0.0.1',18768), Handler).serve_forever()
