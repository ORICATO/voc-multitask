"""Class-independent calibration and original-coordinate postprocessing."""
import numpy as np
from metrics import pairs
from infer import quantize

def logit(p,cap=.005):
    p=np.clip(p,cap,1.-cap)
    return np.log(p/(1-p))
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40.,40.)))
def maxima(c,x):
    val=np.zeros(20,np.float64)
    np.maximum.at(val,c,x)
    return val
def cols(*x):
    return np.stack(x,-1).astype(np.float64)
def image_x(r):
    s=r['score'];c=r['cat'];sup=np.clip(r['support']/.25,0.,1.)**.5
    vs=[r['g'],r['l']]
    for src in range(2):
        hit=r['source']==src
        vs.append(maxima(c[hit],s[hit]))
    q=r['rq'][:,2]
    region=r['roi'][np.arange(len(c)),1+c]
    v=vs+[maxima(c,s*sup),maxima(c,np.sqrt(q*region*s)),r['peak'],np.minimum(1,np.sqrt(r['mass']/.035))]
    return cols(*v,*[logit(p) for p in vs])
def image_scores(r,pol):
    x=image_x(r)
    if pol.get('image_method')=='local':return .22*x[:,0]+.78*x[:,1]
    if pol.get('image_method')=='core':return .50*x[:,0]+.50*x[:,1]
    if pol.get('image_method')=='balanced':
        return .17*x[:,0]+.42*x[:,1]+.23*x[:,2]+.10*x[:,3]+.08*x[:,7]
    if pol.get('image_method')=='simple_joint':
        i=r['source']==0
        h=maxima(r['cat'][i],r['score'][i]*(.72+.28*np.sqrt(np.minimum(1.,r['support'][i]/.25))))
        return .155*(x[:,0]+x[:,1])+.55*h+.14*np.sqrt(np.minimum(1.,r['mass']/.018))
    if 'image' in pol:
        return apply_lr(x,pol['image'])
    return .10*x[:,0]+.37*x[:,1]+.24*x[:,2]+.16*x[:,3]+.08*x[:,5]+.05*x[:,7]
def aligned(r,move):
    box=r['box'];c=r['cat'];s=r['score'];source=r['source']
    w,h=r['geo'][:2]
    cross=pairs(box,box)*(source[:,None]!=source)*(c[:,None]==c)
    other=(cross*s[None,:]).max(1,initial=0)
    near=cross.max(1,initial=0)
    shift=np.clip(r['offset'],-.27,.27)
    wh=box[:,2:]-box[:,:2]
    raw=box+np.column_stack([wh,-wh])*shift*move
    vote=cross**4*s[None,:]**1.5
    amount=vote.sum(-1,keepdims=True)
    weight=(.35*np.minimum(1.,amount/.16))
    adjusted=(1.-weight)*raw+weight*(vote@raw)/amount.clip(min=1e-8)
    return np.clip(adjusted,0,[w,h,w,h]),other,near
def box_x(r,p,move):
    b,other,near=aligned(r,move)
    c=r['cat'];s=r['score'];source=r['source']
    loc=r['roi'][np.arange(len(c)),1+c]
    support=r['support'];roi=r['rq']
    wh=np.maximum(1,b[:,2:]-b[:,:2])
    area=wh.prod(1)/np.prod(r['geo'][:2])
    size=np.log(area.clip(min=.0002))
    peak=maxima(c,s)
    # Agreement of the two independent location estimates, region scores and class evidence.
    x=cols(s,logit(s),s*source,(logit(s)+1.5)*source,source,
           other,near,loc,roi[:,0],roi[:,2],roi[:,3],r['qual'],support,
           p[c],r['l'][c],peak[c]-s,np.sqrt(s*loc),size,np.abs(np.log(wh[:,0]/wh[:,1])),
           np.linalg.norm(r['offset'],axis=1),np.sqrt(support.clip(min=0)))
    return b,x
def raw_scores(r,p,pol):
    if pol.get('box_method')=='rank':
        from ranker import score
        return score(r,pol)
    if pol.get('box_method')=='support':
        from support import support
        return support(r,p,pol)
    boxes,x=box_x(r,p,pol['move'])
    if 'box' in pol:return boxes,apply_lr(x,pol['box'])
    return boxes,(.44*x[:,0]+.16*x[:,5]+.18*x[:,7]+.14*x[:,9]+.08*x[:,10])*(.65+.25*p[r['cat']]+.10*np.minimum(1,x[:,12]*4))
def suppress(boxes,score,c,threshold=.53,discount=.8):
    o=pairs(boxes,boxes)*(c[:,None]==c)
    order=np.argsort(-score,kind='stable')
    live=np.ones(len(c),bool);out=score.copy()
    for i in order:
        if not live[i]:continue
        hit=o[i]>threshold
        hit[i]=False;live[hit]=False
        if discount:
            affected=live&(score<score[i])
            out[affected]*=np.exp(-discount*o[i,affected]**2*score[i])
    return np.where(live,out,0.)
def detect(r,p,pol):
    box,confidence=raw_scores(r,p,pol)
    c=r['cat']
    sc=suppress(box,confidence,c,pol['nms'],pol['discount'])
    order=np.argsort(-sc,kind='stable')
    idx=order[sc[order]>=pol.get('min_score',.002)]
    f=cols(*box.T,c,sc)[idx]
    return quantize(f,tuple(r['geo'][1::-1])),f,idx

def fit_lr(X,y,l2=18.):
    # Newton iterations on weighted-free binary logistic risk, with a ridge penalty.
    X=np.asarray(X,dtype=np.float64);y=y.astype(np.float64)
    mean=X.mean(0);sd=X.std(0).clip(min=.06)
    z=np.column_stack([np.ones(len(X)),((X-mean)/sd).clip(-6,6)])
    w=np.zeros(z.shape[1]);w[0]=logit(y.mean(),1e-6)
    penalty=np.eye(len(w))*l2;penalty[0,0]=1e-7
    for _ in range(40):
        prob=sigmoid(z@w)
        h=z.T@((prob*(1-prob))[:,None]*z)+penalty
        grad=z.T@(prob-y)+penalty@w
        diff=np.linalg.solve(h,grad)
        step=1.
        old=np.logaddexp(0.,z@w).sum()-y@(z@w)+.5*w@penalty@w
        while step>1.e-5:
            new=w-step*diff
            risk=np.logaddexp(0.,z@new).sum()-y@(z@new)+.5*new@penalty@new
            if risk<=old+1.e-9:break
            step*=.5
        w=new
        if np.max(np.abs(step*diff))<1e-6:break
    return dict(mean=mean.tolist(),sd=sd.tolist(),coef=w.tolist(),l2=float(l2))
def apply_lr(x,reg):
    z=((x-reg['mean'])/reg['sd']).clip(-6,6)
    return sigmoid(z@reg['coef'][1:]+reg['coef'][0])
def fit_image(recs,Y,l2=18.):
    X=np.stack([image_x(r) for r in recs])
    return fit_lr(X[Y!=0],Y[Y!=0]>0,l2)
def fit_box(recs,gt,rule,l2=35.):
    x=[];y=[]
    for r,(gb,gc) in zip(recs,gt,strict=True):
        p=image_scores(r,rule)
        box,xx=box_x(r,p,rule['move'])
        # Discrete VOC boxes match the same geometry used in the exported XML.
        ib=np.column_stack([np.floor(box[:,:2]),np.ceil(box[:,2:])])
        ov=(pairs(ib,gb)*(r['cat'][:,None]==gc)).max(1,initial=0.)
        x.append(xx);y.append((ov>=.5)*.88+np.clip((ov-.4)/.5,0,1)*.12)
    return fit_lr(np.concatenate(x),np.concatenate(y),l2)
BASE_RULE=dict(move=.75,nms=.53,discount=1.,min_score=.002,threshold=.42)
