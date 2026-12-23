"""Post-lock paired assessment of two saved prediction ZIPs, not an optimization procedure."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import outer,targets,paths,annotation,ROOT,read,sha,save,table,NAMES
from metrics import confusion,report,match,ious,det_result,f1
from exports import read_export
from uncertainty import distribution,interval
def run(old,now,out):
    ids=outer()[1]
    shapes,bb,cc=zip(*(annotation(i) for i in ids))
    gt=list(zip(bb,cc));y=targets(ids)
    masks=[]
    for i in ids:
        with Image.open(paths(i)[2]) as im:masks.append(np.array(im))
    s=[];b=[];m=[];cat=[]
    for path in [old,now]:
        p,d,z=read_export(path,ids,shapes)
        mats=np.stack([confusion(a,t) for a,t in zip(z,masks,strict=True)])
        s.append(report(y,p,gt,d,mats))
        b.append(distribution(y,p,gt,d,mats))
        cat.append([f1(p,y),det_result(d,gt)[0],det_result(d,gt,.75)[0],ious(mats.sum(0))[1:]])
        m.append([np.concatenate([np.isin(np.arange(len(g[0])),match(q,g,t)) for q,g in zip(d,gt)]) for t in (.5,.75)])
    diff={k:s[1][k]-s[0][k] for k in ('F1','AP50','AP75','mIoU','mean')}
    sizes=np.concatenate([np.sqrt((b0[:,2:]-b0[:,:2]).prod(1))*512/max(sh) for sh,b0 in zip(shapes,bb)])
    counts=[]
    for label,valid in [('all',sizes>=0),('small',sizes<32),('medium',(sizes>=32)&(sizes<96)),('large',sizes>=96)]:
        for j,t in enumerate([.5,.75]):
            a=m[0][j][valid];c=m[1][j][valid]
            counts.append(dict(size=label,iou=t,gt=len(a),before=a.sum(),after=c.sum(),gained=(c&~a).sum(),lost=(a&~c).sum()))
    result=dict(before_sha256=sha(old),after_sha256=sha(now),before=s[0],after=s[1],delta=diff,paired=interval(b[1]-b[0]),matching=counts)
    save(out/'paired.json',result)
    table(out/'size.csv',counts)
    table(out/'by_class.csv',[dict(category=name,**{f'{k}_{kind}':value for j,k in enumerate(['F1','AP50','AP75','IoU'])
         for kind,value in [('before',cat[0][j][i]),('after',cat[1][j][i]),('delta',cat[1][j][i]-cat[0][j][i])]}) for i,name in enumerate(NAMES)])
    print(s,diff,result['paired'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path);p.add_argument('current',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.old,a.current,a.out)
