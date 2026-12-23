import base64
import html
import io
from pathlib import Path
import shlex
import sys
import zipfile
from http.server import ThreadingHTTPServer


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clean_plant_transfer"))
from local_receiver import Handler, PAGE

PROJECT = Path("大作业/原图盆栽识别_权重编辑与检测辅助")
ROOT = "/workspace/voc_epoch21_verify_20261204/clean_plant3_20261205"
SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/voc_epoch21_verify_20261204/baseline_deps:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "Started $(date -u +%FT%TZ) at $PWD"
python -u run_single.py
echo "Finished independent forward $(date -u +%FT%TZ)"
python -m zipfile -c fresh_results.zip output cloud.log
base64 -w100 fresh_results.zip > fresh_results_b64.txt
cp fresh_results_b64.txt ../fresh_combo_results_latest.txt.partial
mv ../fresh_combo_results_latest.txt.partial ../fresh_combo_results_latest.txt
"""

def command():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(HERE / "run_single.py", "run_single.py")
        z.write(PROJECT / "复现程序/plant_inference.py", "plant_inference.py")
        z.writestr("launch.sh", SCRIPT)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    bootstrap = ("from pathlib import Path; import base64, io, zipfile, subprocess, tempfile, time; "
                 "root=Path.cwd(); p=Path(tempfile.mkdtemp(prefix='fresh_combo_v1_'+time.strftime('%Y%m%d_%H%M%S')+'_',dir=root)); "
                 f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{encoded}'))).extractall(p); "
                 "log=(p/'cloud.log').open('wb'); "
                 "proc=subprocess.Popen(['bash','launch.sh'],cwd=p,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); "
                 "(root/'fresh_combo_current_dir.txt').write_text(p.name+'\\n'); print('FRESH_RUN_STARTED',p,proc.pid)")
    return "cd " + shlex.quote(ROOT) + " && python -c " + shlex.quote(bootstrap)

class Bridge(Handler):
    def do_GET(self):
        if self.path != "/" or self.headers.get("Host") != self.server.local_host:
            return self.send_error(404)
        try:
            cmd = command()
        except FileNotFoundError:
            cmd = ""
        box = ('<label for="command">云端独立运行命令</label><textarea id="command" readonly rows="6">'
               + html.escape(cmd) + '</textarea>')
        self.send_body(200, PAGE.replace("<h1>接收实验 ZIP</h1>", "<h1>独立验证文件传输</h1>" + box).encode(), "text/html; charset=utf-8")

if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 18746), Bridge) as srv:
        srv.local_host = "127.0.0.1:18746"
        srv.destination = HERE / "retrieved.zip"
        srv.serve_forever()
