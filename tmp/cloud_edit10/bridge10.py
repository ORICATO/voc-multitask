import base64
import html
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import zlib

from package_launch import build

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"clean_plant_transfer"))
from local_receiver import Handler, PAGE


class Bridge(Handler):
    def do_GET(self):
        if self.path!="/" or self.headers.get("Host")!=self.server.local_host:
            return self.send_error(404)
        code,_=build()
        payload=base64.b64encode(zlib.compress(code.encode(),9)).decode()
        command="python -c \"import base64,zlib;exec(zlib.decompress(base64.b64decode('%s')))\"" % payload
        box='<label for="command">Cloud Studio 启动命令</label><textarea id="command" readonly>'+html.escape(command)+'</textarea>'
        page=PAGE.replace("<h1>接收实验 ZIP</h1>","<h1>Cloud Studio 权重编辑实验</h1>"+box)
        self.send_body(200,page.encode(),"text/html; charset=utf-8")

if __name__=="__main__":
    with ThreadingHTTPServer(("127.0.0.1",18759),Bridge) as http:
        http.local_host="127.0.0.1:18759"
        http.destination=HERE/"cloud_edit10_retrieved.zip"
        http.serve_forever()
