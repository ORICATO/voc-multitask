from pathlib import Path
import json,sys,random,math
base=Path(__file__).resolve().parent
proj=base.parents[1]/'最新模型_VOC_1214'
sys.path.insert(0,str(proj/'数据增强消融'))
import env
import numpy as np, torch
from protocol import outer,load,NAMES,targets,sha,read,idsha
from augment import TrainData,prepare,schedule
torch.set_num_threads(3)
ids,va=outer()
args=read(env.BASE/'runs/B/config.json')
assert sha(env.BASE/'augment.py')==args['training_files']['augment.py']
assert idsha(ids)==args['train_hash']
sel=[i['id'] for i in read(base/'first.json')]
lookup={ids.index(i):k for k,i in enumerate(sel)}
seed=args['args']['seed'];bs=args['args']['batch']
class RandLog(random.Random):
    def __init__(self,n):
        self.log=[]
        super().__init__(n)
    def random(self):
        x=super().random()
        self.log.append(x)
        return x
ds=TrainData.__new__(TrainData)
ds.ids=ids;ds.y=targets(ids)
ds.data={j:load(ids[j]) for j in lookup}
options={k:[] for k in range(len(sel))}
def geo(hw,r):
    h,w=hw;s=576/max(hw);u=r.uniform
    r.random()
    if r.random()<.84:s*=math.exp(u(-.33,.435))
    aspect=math.exp(u(-.095,.095)) if r.random()<.75 else 1
    a,b=round(w*s*aspect),round(h*s/aspect)
    fx,fy=(.5,.5) if r.random()<.23 else (u(0,1),u(0,1))
    ox,oy=round((576-a)*fx),round((576-b)*fy)
    r.random()
    flip=r.random()<.5
    return (a,b,ox,oy,flip)
for ep in range(1,31):
    order=list(range(len(ids)));rng=random.Random(seed*1000+ep);rng.shuffle(order)
    for j in range((len(ids)+3)//4):
        items=order[j*bs:j*bs+bs]
        if not any(i in lookup for i in items):continue
        side,prob=schedule('basic',False,ep,rng)
        assert side==576 and prob==0
        se=seed*100000+ep*10000+j
        r=RandLog(se)
        for t,i in enumerate(items):
            st=r.getstate()
            if i not in lookup:geo((500,500),r);continue
            im,mask,b,c=ds.data[i];h,w=im.shape[:2]
            a,ah,ox,oy,flip=geo((h,w),r)
            if not flip: continue
            gain=(a*ah)/(w*h)*(max(h,w)/576)**2
            q=b*np.array([a/w,ah/h,a/w,ah/h])
            q[:,::2]=a-q[:,2::-2];q+=np.array([ox,oy,ox,oy])
            clip=q.clip(0,576);rat=(clip[:,2:]-clip[:,:2]).prod(1)/(q[:,2:]-q[:,:2]).prod(1)
            if rat.min()<.69: continue
            center=(clip[:,:2]+clip[:,2:])/2/576
            old=(b[:,:2]+b[:,2:])/2/np.array([w,h])-.5
            old=old*np.array([w,h])/max(w,h)+.5
            shift=float(np.hypot(*(center-old).T).mean())
            scale=(min(w,h)/max(w,h))
            coverage=min(a,576)*min(ah,576)/576**2
            score=shift*1.65+min(2.15,gain)*.27+coverage*.2+rat.min()*.15
            options[lookup[i]].append(dict(score=float(score),epoch=ep,batch=j,slot=t,geometry=[a,ah,ox,oy,flip],seed=se,shift=shift,area=gain,keep=rat.tolist(),batchIds=items))
chosen=[10,4,6,9,13,16,20,21,29,30,31,37,42,44,48,49,50,54,61,62,63,74,75,78,79,80,85,91,94,95]
infos=[]
for k in chosen:
    ind=ids.index(sel[k]);ops=sorted(options[k],key=lambda s:-s['score'])
    if not ops:continue
    for cnt,r in enumerate(ops[:1]):
        name=str(k)+'_'+str(cnt);t=r['slot'];s=r['seed'];sample=r['batchIds']
        for i in sample:
            if i not in ds.data:ds.data[i]=load(ids[i])
        info=dict(id=sel[k],name=name,**r)
        for g,mode in [('A','none'),('B','basic')]:
            ds.mode=mode
            batch=ds.batch(sample,576,0.,s)
            torch.manual_seed(142)
            xx,v,m,b,c,y=prepare(batch,'cpu',mode)
            img=(xx[t].permute(1,2,0).numpy()*[.229,.224,.225]+[.485,.456,.406]).clip(0,1)
            full=np.rint(img*255).astype(np.uint8)
            full.tofile(base/f'{name}{g}.bin')
            m[t].numpy().tofile(base/f'{name}{g}.mask')
            info[g]={'boxes':b[t][c[t]>=0].tolist(),'classes':[NAMES[ci] for ci in c[t][c[t]>=0].tolist()],'labels':[NAMES[ci] for ci in np.where(y[t].numpy()>0)[0]]}
        infos.append(info)
        print(name,info['id'],info['A']['classes'],r['epoch'], round(r['shift'],3),round(r['area'],2))
(base/'pairs.json').write_text(json.dumps(infos,ensure_ascii=False,indent=2),'utf8')

