
import sys,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
MODEL=BASE.parent/'模型与对照/VOC_1214'
sys.path[:0]=[str(MODEL/'src'),str(MODEL/'local/lib')]
os.environ['VOC_DATA']=str(BASE.parent/'复现数据/VOCdataset')
import sys,json,time,zipfile,hashlib
from pathlib import Path
import numpy as np,torch
from evaluate import integrity
from predict import Predictor,DEFAULT
from protocol import ROOT,load,read,sha,outer,targets,save
from infer import inputs,finish,native
from exports import PredictionZip,read_export
from metrics import report,confusion
from unified import numpy_record
from segment import final_prediction
from PIL import Image
folder=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'重新推理'
folder.mkdir(exist_ok=False,parents=True)
tr,ids=outer()
torch.set_num_threads(4)
lock=integrity(DEFAULT)
assert lock['sha256']==read(ROOT/'validation/verified.json')['weight']
model=Predictor(DEFAULT,'cuda')
cache={}; calls=[]
def capture(m,args,out):cache['output']=out[0]
model.model.core.register_forward_hook(capture)
model.model.core.backbone.register_forward_hook(lambda m,inps,z:calls.append(len(inps[0])))
print('Checking',len(ids),'locked predictions on',torch.cuda.get_device_name(),flush=True)
t=time.monotonic()
samples=[load(i) for i in ids]
shapes=[a[1].shape for a in samples]
truth=targets(ids)
cp,cd,cm=read_export(ROOT/'validation/predictions.zip',ids,shapes)
dest=folder/'基础三头_验证315.zip'
out=PredictionZip(dest)
with torch.inference_mode():
 for i,(sid,(img,m,b,c)) in enumerate(zip(ids,samples)):
    x,v,g=inputs([img],model.side,'cuda')
    records=model.model(x,v,g)
    complete=final_prediction(numpy_record(records[0]),model.pol,model.device)
    assert np.array_equal(complete['mask'],cm[i]) and np.array_equal(complete['present'],cp[i]),sid
    assert np.allclose(complete['det'],cd[i],atol=5.1e-13,rtol=0),sid
    core=finish(native(cache.pop('output'),0,g[0]),'native')
    out.add(sid,core)
    if i%50==0:print(i+1,round(time.monotonic()-t,1),flush=True)
out.close()
p,d,m=read_export(dest,ids,shapes)
scores=report(truth,p,[a[2:] for a in samples],d,np.stack([confusion(b,a[1]) for b,a in zip(m,samples)]))
print(scores,calls.count(1),flush=True)
expected=read(ROOT/'validation/native/scores.json')
errors={k:abs(expected[k]-val) for k,val in scores.items()}
assert max(errors.values())<1.e-10 and calls==[1]*315,errors
save(folder/'基础三头核验.json',dict(weight=lock['sha256'],images=len(ids),reproduced_full=True,backbone_calls=len(calls),errors=errors,archive=sha(dest),scores=scores))
