from rmodel import load_r
import numpy as np, json
from pathlib import Path
from inference import preprocess
im=Path('2008_003379.jpg')
net=load_r()
f=[]
hk=net.plus.original.student.backbone.register_forward_hook(lambda m,x,y:f.append([t[0].detach().cpu().numpy() for t in y]))
out=net.predict(im,'R')
hk.remove()
assert len(f)==1
assert np.array_equal(out["mask"].flatten(),np.fromfile("2008_003379r.bin",dtype=np.uint8))
print('same segmentation; forward passes',len(f))
maps={}
for j,ft in enumerate(f[0],2):
 c,h,w=ft.shape
 lo=int(np.ceil(85*h/512-.5))
 hi=int(np.ceil(426*h/512-.5))
 valid=ft[:,lo:hi,:].transpose(1,2,0).copy()
 print('C',j,c,h,w,valid.shape)
 center=valid.mean((0,1))
 rel=np.linalg.norm(valid-center,axis=2)
 rms=np.sqrt((valid**2).mean(axis=2))
 for k,a in [('distance',rel),('rms',rms)]:
  l,u=np.quantile(a,[.02,.98])
  maps[k+str(j)]={'width':w,'height':hi-lo,'v':((a-l)/(u-l)).clip(0,1).round(5).ravel().tolist()}
Path("activation.json").write_text(json.dumps(maps),encoding='utf-8')
