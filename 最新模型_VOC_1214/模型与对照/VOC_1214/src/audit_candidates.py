"""Candidate coverage, independently of class ranking. Exploratory analysis on development folds only."""
from types import SimpleNamespace
import numpy as np
from protocol import WORK,table,save
from metrics import pairs,det_result,f1
from calibrate import Cache,make,options
from policy import aligned,detect,image_scores

def coverage(cache,show=True):
    counts=[]
    for r,(gb,gc) in zip(cache.records,cache.gt):
        side=576
        s=np.sqrt((gb[:,2:]-gb[:,:2]).prod(1))*side/max(r['geo'][:2])
        for move in ('raw',0.,.5,.85,1.):
            box=r['box'] if move=='raw' else aligned(r,move)[0]
            box=np.column_stack([np.floor(box[:,:2]),np.ceil(box[:,2:])])
            v=pairs(gb,box)*(gc[:,None]==r['cat'])
            hit0=v[:,r['source']==0].max(1,initial=0)
            hit1=v[:,r['source']==1].max(1,initial=0)
            highest=np.maximum(hit0,hit1)
            for i in range(len(s)):
                counts.append((move,int(gc[i]),s[i],hit0[i],hit1[i],highest[i]))
    rows=[]
    for move in ('raw',0.,.5,.85,1.):
        x=np.array([v[1:] for v in counts if v[0]==move])
        for name,keep in [('all',x[:,1]>=0),('small',x[:,1]<32),('medium',(x[:,1]>=32)&(x[:,1]<96)),('large',x[:,1]>=96)]:
            v=x[keep,2:]
            rows.append(dict(move=move,size=name,GT=len(v),dense=(v[:,0]>=.5).sum(),fine=(v[:,1]>=.5).sum(),pool=(v[:,2]>=.5).sum(),pool75=(v[:,2]>=.75).sum()))
    if show:
        for row in rows:
            if row['size']=='all' or row['move']=='raw':print(*row.values(),flush=True)
    table(cache.path/'coverage.csv',rows)
def quick(f):
    print(f.path,flush=True)
    coverage(f)
    # Five-way leave-group-out ranking diagnostic, separate from the final cross-fold calibration.
    ind=np.arange(len(f.records))
    folds=[SimpleNamespace(records=[f.records[j] for j in ind if j%5!=k],gt=[f.gt[j] for j in ind if j%5!=k],y=f.y[ind%5!=k]) for k in range(5)]
    for move in (0.,.5,.85,1.):
        rules=[make([a],dict(options(),move=move)) for a in folds]
        p=np.stack([image_scores(r,rules[i%5]) for i,r in enumerate(f.records)])
        det=[detect(r,p[i],rules[i%5])[0] for i,r in enumerate(f.records)]
        print('move',move,'| F1, AP, AP75',*(round(float(x)*100,3) for x in (f1(p>=.42,f.y).mean(),det_result(det,f.gt)[0].mean(),det_result(det,f.gt,.75)[0].mean())),flush=True)
if __name__=='__main__':
    import sys
    for cache in sys.argv[1:]:quick(Cache(WORK/cache))
