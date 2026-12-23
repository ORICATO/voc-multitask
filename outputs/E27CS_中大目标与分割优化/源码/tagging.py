"""Shared, class-agnostic fusion of mask occupancy and detection support. C thresholds remain fixed."""
import numpy as np
from settings import area512,plan,read
def features(d):
    original=d["class_probabilities"].astype(float)
    native=d["image"].astype(float)
    pk=(d["local"].astype(float)-38.)/8.
    keep=area512(d["boxes"],d["shape"])>=64**2
    strongest=np.zeros(20)
    np.maximum.at(strongest,d["labels"][keep]-1,d["scores"][keep])
    mask=np.bincount(d["mask"].ravel(),minlength=21)[1:]/d["mask"].size
    logits=d["low"].astype(np.float32)
    margin=logits[1:]-logits.max(0)[None]
    certain=(logits[1:]-logits[0]).max((1,2))
    peak=margin.max((1,2))
    mass=np.log1p(1000*mask)
    sig=lambda x:1./(1.+np.exp(-np.clip(x,-25,25)))
    soft=np.exp((margin/2.).clip(-25,0)).mean((1,2))
    x=np.stack([original,native,pk.clip(-4,5),sig(pk),strongest,np.sqrt(strongest),mass,
                (mask>.001),np.sqrt(mask),np.log1p(soft*100),peak.clip(-20,0),certain.clip(-20,30),
                (original*strongest),original*mass],axis=1)
    return x.astype(float)
def probability(x,fit):
    norm=((x-np.asarray(fit["avg"]))/np.asarray(fit["sd"])).clip(-6,6)
    return 1/(1+np.exp(-(norm@np.asarray(fit["w"])+fit["b"]).clip(-30,30)))
def classify(x,spec):
    old=x[...,0]
    op=spec["method"]
    if op=="baseline":return old
    if op=="regression":alt=probability(x,spec["model"])
    elif op=="mask":alt=(np.exp(x[...,6])-1).clip(0,4)**.5/2
    elif op=="box":alt=x[...,4]
    elif op=="weak":alt=x[...,5]
    elif op=="peak":alt=x[...,3]
    else:raise KeyError(op)
    score=old*(1.-spec["mix"])+alt*spec["mix"]
    if spec["guard"]=="rescue":score=np.maximum(score,old)
    if spec["guard"]=="veto":score=np.minimum(score,old)
    return score.clip(0,1)

if __name__=="__main__":
    from protocol import get,ids,foreground,save_csv,average_f1,ROOT,WORK,write
    from scipy.optimize import minimize
    def load(split):
        ss=ids("train" if split=="jitter" else split)
        cols=["class_probabilities","image","local","boxes","scores","labels","shape","mask","low"]
        return np.stack([features(get(i,split if split!="development" else "validation",cols)) for i in ss]),foreground(ss)
    def fit(x,y,reg):
        f=x[y!=0];t=(y[y!=0]==1).astype(float)
        avg=f.mean(0);sd=f.std(0).clip(.01)
        z=np.column_stack([((f-avg)/sd).clip(-6,6),np.ones(len(t))])
        def criterion(w):
            a=z@w
            loss=(np.logaddexp(0,a)-a*t).sum()+.5*reg*np.sum(w[:-1]**2)
            grad=z.T@(1/(1+np.exp(-a.clip(-50,50)))-t)
            grad[:-1]+=reg*w[:-1]
            return loss,grad
        sol=minimize(criterion,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True,options={"ftol":1.e-12,"maxiter":200})
        assert sol.success
        return dict(avg=avg,sd=sd,w=sol.x[:-1],b=sol.x[-1])
    td=load('train');print('original ready',flush=True)
    jd=load('jitter');print('augmented ready',flush=True)
    x,y=load('development')
    all_models={};configs=[dict(method="baseline",mix=0.,guard="both")]
    cuts=np.array(plan()["classification"]["thresholds"])
    for reg in [4.,64.,256.]:
        all_models[str(reg)]=fit(np.vstack([td[0],jd[0]]),np.vstack([td[1],jd[1]]),reg)
    for k in ("regression","mask","box","weak","peak"):
        for mix in [.10,.20,.35]:
            for guard in ["both","rescue","veto"]:
                for rk in (list(all_models) if k=="regression" else [""]):
                    configs.append(dict(method=k,mix=mix,guard=guard,reg=rk))
    rows=[]
    for spec in configs:
        score=classify(x,{**spec,"model":all_models.get(spec.get("reg"))})
        present=score>=cuts
        changed=(present!=(x[...,0]>=cuts))&(y!=0)
        rows.append(dict(**spec,f1=float(average_f1(present,y).mean()),improved=int((changed&(present==(y==1))).sum()),
          worsened=int((changed&(present!=(y==1))).sum()),fp=int((present&(y==-1)).sum()),fn=int((~present&(y==1)).sum())))
    save_csv(ROOT/"tag_dev.csv",rows)
    write(WORK/"tag_train.json",all_models)
    for k in ("baseline","regression","mask","box","weak","peak"):
        print(k,max((r for r in rows if r["method"]==k),key=lambda r:r["f1"]))

