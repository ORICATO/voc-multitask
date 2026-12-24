"""Candidate generation by connected components of the model's own stride-four mask."""
import cv2,numpy as np
from metrics import pairs

def components(r):
    w,h,a,b,dx,dy=map(int,r['geo'])
    z=r['seg'].astype(np.float32)
    y,x=np.ogrid[:z.shape[1],:z.shape[2]]
    inside=(4*x+2>=dx)&(4*x+2<dx+a)&(4*y+2>=dy)&(4*y+2<dy+b)
    group=z.argmax(0)*inside
    m=z.max(0);strength=1/np.exp(z-m).sum(0)
    boxes=[]
    for cat in np.unique(group):
        if not cat:continue
        region=(group==cat).astype(np.uint8)
        closed=cv2.morphologyEx(region,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,labels,stats,centers=cv2.connectedComponentsWithStats(closed)
        for k in range(1,n):
            x0,y0,bw,bh,ar=stats[k]
            if ar<8 or min(bw,bh)<2:continue
            u=strength[(labels==k)&(group==cat)]
            if not len(u):continue
            bx=(np.array([x0-1,y0-1,x0+bw+1,y0+bh+1])*4-[dx,dy,dx,dy])*[w/a,h/b,w/a,h/b]
            bx=bx.clip(0,[w,h,w,h])
            if min(bx[2:]-bx[:2])<2:continue
            boxes.append([*bx,int(cat-1),u.mean(),ar/(bw*bh),ar])
    return np.array(boxes,dtype=np.float64).reshape(-1,8)

def supplement(f,r,p,params):
    extra=r['component']
    if not len(extra):return f
    c=extra[:,4].astype(int)
    ov=pairs(extra[:,:4],f[:,:4])*(c[:,None]==f[:,4])
    support=(ov*np.sqrt(f[:,5])).max(1,initial=0)
    d=extra[:,5]**2*(p[c]*.5+r['l'][c]*.5)*np.minimum(1,extra[:,7]/70.)**.20
    score=params.get('gain',.18)*d*(.45+support)
    # Keep these only as low-score fallback boxes, suppressed by confident dense detections.
    blocked=(ov*(f[:,5]>=.02)).max(1,initial=0)
    keep=(blocked<params.get('limit',.5))&(score>=.003)
    z=np.vstack([f,np.column_stack([extra[:,:5],score])[keep]])
    return z[np.argsort(-z[:,5],kind='stable')[:100]]
def check(cache):
    from calibrate import Cache
    from protocol import WORK
    from policy import image_scores,detect
    from infer import quantize
    from metrics import det_result
    from support_test import rules
    from collections import Counter
    f=Cache(WORK/cache);print(cache,flush=True)
    stats=Counter()
    for r,sid,(b,c) in zip(f.records,f.ids,f.gt):
        with np.load(f.path/(sid+'.npz')) as file:r['component']=components(dict(r,seg=file['seg']))
        hit=pairs(b,r['box'])*(c[:,None]==r['cat'])
        alt=pairs(b,r['component'][:,:4])*(c[:,None]==r['component'][:,4])
        stats['gt']+=len(c);stats['new']+=len(r['component'])
        stats['mask_matched']+=(alt.max(1,initial=0)>=.5).sum()
        stats['unique']+=((hit.max(1,initial=0)<.5)&(alt.max(1,initial=0)>=.5)).sum()
    print(stats,flush=True)
    for k in [0,12]:
        pol=rules()[k]
        pred=[(image_scores(r,pol),detect(r,None,pol)[1]) for r in f.records]
        for gain,limit in [(0,.45),(.05,.45),(.15,.55),(.40,.55),(.70,.65)]:
            data=[quantize(supplement(x,r,p,dict(gain=gain,limit=limit)),tuple(r['geo'][1::-1])) for r,(p,x) in zip(f.records,pred)]
            print(k,gain,limit,*(round(det_result(data,f.gt,t)[0].mean()*100,3) for t in (.5,.75)),flush=True)
if __name__=='__main__':
    import sys
    for cache in sys.argv[1:]:check(cache)
