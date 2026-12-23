from pathlib import Path
import numpy as np,sys,json
root=Path(__file__).resolve().parents[2]/"最新模型_VOC_1214"
ab=root/"数据增强消融"
sys.path.insert(0,str(ab))
import env,protocol as pr,metrics
from exports import read_export
tr,va=pr.outer()
samples=[pr.load(sid) for sid in va]
pred=[read_export(env.WORK/g/'validation/predictions.zip',va,[m.shape for _,m,b,c in samples]) for g in 'ABC']
rows=[]
for i,(img,m,b,c) in enumerate(samples):
    if len(c)!=1 or img.shape[0]>img.shape[1]:continue
    k=c[0]
    if (m==k+1).mean()<.03:continue
    out=[]
    for p,d,s in pred:
        dm=d[i];dd=dm[dm[:,4]==k]
        top=dd[:1]
        if not len(top) or top[0,5]<.50:break
        iou=float(metrics.pairs(top[:,:4],b)[0][0])
        val=metrics.ious(metrics.confusion(s[i],m))[k+1]
        out.append((round(iou,4),round(float(val),4),round(float(top[0,5]),3)))
    if len(out)==3:
        a,base,f=out
        rows.append((round(f[0]-base[0]+base[1]-f[1],3),va[i],pr.NAMES[k],out))
for r in sorted(rows,reverse=True)[:12]:print(r)
print('more examples')
for r in sorted(rows,key=lambda x:x[3][2][0]-x[3][0][0],reverse=True)[:12]:print(r)
