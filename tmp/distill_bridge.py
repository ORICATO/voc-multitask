"""Transfer this experiment's sources and compact receipts through its browser."""
import base64
import hashlib
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
from pathlib import Path
import urllib.parse
import zipfile

ROOT=Path(__file__).resolve().parents[1]/"outputs/检测教师蒸馏"
REMOTE="/workspace/voc_epoch21_verify_20261204/det_teacher_pilot_v1"
FILES=("pilot_data.py","run_pilot.py","student.py","teacher.py","evidence.py","cloud_pilot.sh")


class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        blob=('<!doctype html><meta charset="utf-8">'+body).encode()
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self):
        if self.path in {"/start","/audit","/val315","/full","/evalfull","/selective","/yolo26","/yolodiag","/yoloofficial","/yolokd","/yolofullkd"}:
            purpose={"/start":"pilot","/audit":"audit","/val315":"compare_val315",
                     "/full":"teacher_full","/evalfull":"eval_full","/selective":"selective",
                     "/yolo26":"yolo26_teacher","/yolodiag":"yolo26_diagnose",
                     "/yoloofficial":"yolo26_official","/yolokd":"yolo26_kd",
                     "/yolofullkd":"yolo26_full_kd"}[self.path]
            files={"pilot":FILES,"audit":("dev_native.py","audit_pilot.py","cloud_audit.sh"),
                   "compare_val315":("compare_val315.py","cloud_compare_val315.sh"),
                   "teacher_full":("teacher_full.py","cloud_teacher_full.sh"),
                   "eval_full":("eval_full.py","verify_full_result.py","cloud_eval_full.sh"),
                   "selective":("selective/student.py","selective/run_selective.py","selective/cache.py",
                               "selective/score.py","selective/cloud_selective.sh"),
                   "yolo26_teacher":tuple("yolo26_teacher/"+name for name in
                                          ("prepare_yolo.py","train_yolo.py","eval_yolo.py","cloud_yolo26_teacher.sh")),
                   "yolo26_diagnose":tuple("yolo26_teacher/"+name for name in
                                           ("diagnose_pilot.py","cloud_yolo26_diagnose.sh")),
                   "yolo26_official":tuple("yolo26_teacher/"+name for name in
                                           ("eval_yolo_official.py","cloud_yolo26_official.sh")),
                   "yolo26_kd":tuple("yolo26_kd/"+name for name in (
                       "cache_yolo.py","run_yolo_kd.py","report_yolo_kd.py","archive_yolo_kd.py",
                       "cloud_yolo26_kd.sh")),
                   "yolo26_full_kd":tuple("yolo26_full_kd/"+name for name in (
                       "full_cache.py","backbone_student.py","run_full_kd.py","report_full_kd.py",
                       "archive_full_kd.py","cloud_yolo26_full_kd.sh"))}[purpose]
            if not all((ROOT/name).is_file() for name in files):
                return self.reply("准备中")
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
                for name in files:
                    if purpose.startswith("yolo26_"):
                        z.writestr(Path(name).name,(ROOT/name).read_bytes().replace(b"\r\n",b"\n"))
                    else:
                        z.write(ROOT/name,Path(name).name)
            data=buf.getvalue()
            digest=hashlib.sha256(data).hexdigest()
            packet=base64.b64encode(data).decode()
            remote=REMOTE+"/selective_v1" if purpose=="selective" else REMOTE
            if purpose=="yolo26_full_kd":
                remote="/workspace/voc_epoch21_verify_20261204/yolo26_full_kd_20261207"
            elif purpose=="yolo26_kd":
                remote="/workspace/voc_epoch21_verify_20261204/yolo26_kd_20261207"
            elif purpose.startswith("yolo26_"):
                remote="/workspace/voc_epoch21_verify_20261204/yolo26l_teacher_20261207"
            s=(f"mkdir -p {remote} && cd {remote} && printf %s {packet} | base64 -d > {purpose}_source.zip "
               f"&& echo '{digest}  {purpose}_source.zip' | sha256sum -c - "
               f"&& unzip -oq {purpose}_source.zip && nohup bash cloud_{purpose}.sh >> {purpose}.log 2>&1 < /dev/null &")
            return self.reply('<textarea aria-label="蒸馏启动命令">'+html.escape(s)+'</textarea>')
        self.reply('<form method="post"><textarea name="packet" aria-label="蒸馏结果"></textarea><button>保存蒸馏结果</button></form>')

    def do_POST(self):
        n=int(self.headers["Content-Length"])
        if not 0<n<10_000_000:
            raise ValueError("Invalid archive length")
        raw=urllib.parse.parse_qs(self.rfile.read(n).decode())["packet"][0]
        data=base64.b64decode(raw,validate=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            assert z.testzip() is None
            out=ROOT/"CloudStudio_T4"
            if "full_kd_completion.json" in z.namelist():
                out=out/"YOLO26l全目标骨干蒸馏"
                name="full_kd_brief.zip"
            elif "yolo26_kd_completion.json" in z.namelist():
                out=out/"YOLO26l教师蒸馏"
                name="yolo26_kd_brief.zip"
            elif "yolo26_official_summary.json" in z.namelist():
                out=out/"YOLO26l官方权重"
                name="yolo26_official_brief.zip"
            elif "yolo26_teacher_summary.json" in z.namelist():
                out=out/"YOLO26l教师"
                name="yolo26_teacher_brief.zip"
            elif "selective_summary.json" in z.namelist():
                out=out/"双起点筛选蒸馏"
                name="selective_brief.zip"
            elif "eval_full.json" in z.namelist():
                out=out/"完整1258图教师"
                name="full1258_brief.zip"
            else:
                name="val315_brief.zip" if "compare_val315.json" in z.namelist() else "pilot_brief.zip"
            out.mkdir(parents=True,exist_ok=True)
            for info in z.infolist():
                p=(out/info.filename).resolve()
                assert p.is_relative_to(out.resolve()) and info.file_size < 10_000_000
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(info))
        (out/name).write_bytes(data)
        self.reply("已保存蒸馏结果 "+str(len(data))+" 字节，SHA-256 "+hashlib.sha256(data).hexdigest())

if __name__=="__main__":
    HTTPServer(("127.0.0.1",18765),Handler).serve_forever()
