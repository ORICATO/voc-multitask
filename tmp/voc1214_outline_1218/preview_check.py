from paths_cv import *
import threading,subprocess,shutil
os.environ["VOC_DATA"]=str(d)
os.environ["OMP_NUM_THREADS"]="4"
sys.path[:0]=[str(m/'src'),str(m/'local/lib')]
from demo import HTTPServer, Web, Predictor, torch
from protocol import paths
torch.set_num_threads(4)
print(torch.__version__,torch.cuda.is_available())
with HTTPServer(('127.0.0.1',0), Web) as httpd:
    httpd.net=Predictor()
    httpd.examples={sid:paths(sid)[0] for sid in (m/'examples.txt').read_text(encoding='utf-8-sig').split()}
    calls=[]
    hook=httpd.net.model.core.backbone.register_forward_hook(lambda _m,x,_y: calls.append(tuple(x[0].shape)))
    thread=threading.Thread(target=httpd.serve_forever,daemon=True)
    thread.start()
    try:
        url=f'http://127.0.0.1:{httpd.server_port}/'
        app=shutil.which("node")
        print('testing local preview',url,app)
        job=subprocess.run([app,str(temp/'check_demo.cjs'),url,str(fig),str(d/'trainval/trainval_images/2010_003127.jpg'),str(d/'test/test_images/2011_003019.jpg')], timeout=100)
        print('forward calls',calls)
        assert job.returncode==0 and calls==[(1,3,576,576)]*2
    finally:
        httpd.shutdown()
        hook.remove()
        thread.join()
