"""Local image preview. No upload is written to disk, and no external assets are loaded."""
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import base64,io,json,argparse,time
import numpy as np
from PIL import Image,ImageOps
import torch
from predict import Predictor,DEFAULT,as_json
from protocol import ROOT,DATA,paths
MAX_BYTES=16*1024*1024

def png(arr):
    b=io.BytesIO()
    Image.fromarray(arr).save(b,format='PNG')
    return base64.b64encode(b.getvalue()).decode('ascii')
def inference(net,raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height>14000000 or im.format not in ('JPEG','PNG','WEBP','BMP'):
            raise ValueError('unsupported file')
        x=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    t=time.perf_counter()
    r=net.predict(x)
    elapsed=round(1000*(time.perf_counter()-t))
    out=as_json(r)
    out.update(mask=png(r['mask']),elapsed=elapsed,width=x.shape[1],height=x.shape[0])
    return json.dumps(out,ensure_ascii=False,allow_nan=False).encode('utf-8')
class Web(BaseHTTPRequestHandler):
    def send_body(self,data,mime='application/json',code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path=='/':
            return self.send_body(Path(__file__).with_name('demo.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/info':
            return self.send_body(json.dumps(dict(side=self.server.net.side,device=self.server.net.device.type,
                                  examples=list(self.server.examples),threshold=self.server.net.pol['threshold'])).encode())
        if self.path.startswith('/example/'):
            sid=self.path[9:]
            if sid in self.server.examples:return self.send_body(self.server.examples[sid].read_bytes(),'image/jpeg')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/predict':return self.send_error(404)
        if self.headers.get('X-Local-Inference')!='1':return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not (0<n<=MAX_BYTES):return self.send_error(413)
            data=inference(self.server.net,self.rfile.read(n))
        except (ValueError,Image.DecompressionBombError,OSError):
            return self.send_body(b'{"error":"image"}',code=400)
        except Exception as e:
            print(type(e).__name__,str(e),flush=True)
            return self.send_body(b'{"error":"inference"}',code=500)
        return self.send_body(data)
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,default=DEFAULT);p.add_argument('--port',type=int,default=8736)
    p.add_argument('--open',action='store_true');p.add_argument('--device',choices=['cpu','cuda'])
    a=p.parse_args()
    examples={}
    demo=ROOT/'examples.txt'
    if demo.exists():
        valid=set((ROOT/'splits'/'validation_ids.txt').read_text('utf-8-sig').split())
        for sid in demo.read_text('utf-8-sig').split():
            if sid in valid and paths(sid)[0].is_file():examples[sid]=paths(sid)[0]
    with HTTPServer(('127.0.0.1',a.port),Web) as httpd:
        httpd.net=Predictor(a.weights,a.device)
        httpd.examples=examples
        url=f'http://127.0.0.1:{httpd.server_port}/'
        print('Local inference:',url,flush=True)
        if a.open:
            import webbrowser
            webbrowser.open(url)
        httpd.serve_forever()
