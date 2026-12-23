"""All-point interpolated AP. Coordinates in memory are zero-based, half-open pixels."""
import numpy as np
from protocol import NAMES,table,save
def pairs(boxes,gt):
    a=boxes[:,None,:].astype(np.float64);b=gt[None,:,:].astype(np.float64)
    inter=(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).clip(min=0).prod(-1)
    return inter/((a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter).clip(min=1e-8)
def match(pred,g,t=.5,legacy=False):
    # pred: x0,y0,x1,y1,class-index(0..19),score, sorted by descending score
    b,c=g
    overlap=pairs(pred[:,:4],b)
    overlap[pred[:,4,None]!=c[None,:]]=-1
    out=np.full(len(pred),-1,np.int32)
    if overlap.size:
        used=set()
        for i in np.flatnonzero(overlap.max(1)>=t):
            j=overlap[i].argmax()
            if overlap[i,j]>=t and j not in used:
                out[i]=j;used.add(j)
                if not legacy:overlap[:,j]=-1
    return out
def ap(score,cls,ok,count,pr=False):
    allap=[];curve=[]
    order=np.argsort(-score,kind='stable')
    for j in range(20):
        indices=order[cls[order]==j]
        ranks=np.flatnonzero(ok[indices])+1
        prec=np.arange(1,len(ranks)+1)/ranks
        smooth=np.maximum.accumulate(prec[::-1])[::-1]
        allap.append(smooth.sum()/max(1,count[j]))
        if pr:
            for k,rank in enumerate(ranks):
                curve.append(dict(category=NAMES[j],rank=int(rank),score=score[indices[rank-1]],precision=prec[k],envelope=smooth[k],recall=(k+1)/count[j]))
    return np.array(allap),curve
def f1(p,y):
    mask=y!=0;pos=y>0;pred=p&mask
    tp=(pred&pos).sum(-2)
    return 2*tp/np.maximum(pred.sum(-2)+pos.sum(-2),1)
def confusion(m,g):
    valid=(g!=255)
    return np.bincount(g[valid].astype(np.int32)*21+m[valid],minlength=441).reshape(21,21)
def ious(mat):
    tp=np.diagonal(mat,axis1=-1,axis2=-2)
    union=mat.sum(-2)+mat.sum(-1)-tp
    return np.where(union>0,tp/np.maximum(1,union),np.nan)
def det_result(pred,gt,t=.5,legacy=False,pr=False):
    counts=np.bincount(np.concatenate([g[1] for g in gt]),minlength=20)
    a=np.concatenate(pred)
    ok=np.concatenate([match(p,g,t,legacy)>=0 for p,g in zip(pred,gt,strict=True)])
    apv,curve=ap(a[:,5],a[:,4],ok,counts,pr)
    return apv,ok,curve,counts
def stats(names,tp,fp,fn):
    r=[]
    for j,c in enumerate(names):
        a,b,d=map(int,(tp[j],fp[j],fn[j]))
        r.append(dict(category=c,GT=a+d,TP=a,FP=b,FN=d,precision=a/max(1,a+b),recall=a/max(1,a+d),F1=2*a/max(1,2*a+b+d)))
    return r
def report(y,p,gt,preds,mats,folder=None):
    f=f1(p,y)
    ap50,ok,pr,counts=det_result(preds,gt,pr=folder is not None)
    ap75,_,_,_=det_result(preds,gt,.75)
    mat=mats.sum(0);iou=ious(mat)
    s=dict(N=len(y),F1=f.mean(),AP50=ap50.mean(),AP75=ap75.mean(),mIoU=np.nanmean(iou),
           mean=(f.mean()+ap50.mean()+np.nanmean(iou))/3)
    if folder is not None:
        pred=p&(y!=0)
        tp=(pred&(y>0)).sum(0);fp=(pred&(y<0)).sum(0);fn=(~pred&(y>0)).sum(0)
        tn=(~pred&(y<0)).sum(0)
        rows=stats(NAMES,tp,fp,fn)
        for j,r in enumerate(rows):
            r.update(TN=tn[j],specificity=tn[j]/max(1,tn[j]+fp[j]),accuracy=(tp[j]+tn[j])/(y[:,j]!=0).sum(),ignored=int((y[:,j]==0).sum()))
        s['classification_macro']={k:np.mean([r[k] for r in rows]) for k in ('precision','recall','specificity','accuracy','F1')}
        table(folder/'classification.csv',rows)
        a=np.concatenate(preds);cls=a[:,4].astype(int);show=a[:,5]>=.5
        tp=np.bincount(cls[ok&show],minlength=20)
        fp=np.bincount(cls[~ok&show],minlength=20)
        rows=stats(NAMES,tp,fp,counts-tp)
        for j,r in enumerate(rows):r.update(AP50=ap50[j],AP75=ap75[j])
        s['detection_at_0.5']=dict(GT=counts.sum(),TP=tp.sum(),FP=fp.sum(),FN=counts.sum()-tp.sum(),exported=len(a))
        s['detection_macro_at_0.5']={k:np.mean([r[k] for r in rows]) for k in ('precision','recall','F1')}
        table(folder/'detection.csv',rows)
        if pr:table(folder/'pr.csv',pr)
        tp=np.diag(mat);rows=stats(['background']+NAMES,tp,mat.sum(0)-tp,mat.sum(1)-tp)
        for j,r in enumerate(rows):
            r.update(IoU=iou[j] if np.isfinite(iou[j]) else 'N/A',Dice=r.pop('F1'))
        table(folder/'segmentation.csv',rows)
        s['segmentation_classes']=int(np.isfinite(iou).sum())
        s['segmentation_macro']={k:np.mean([r[k] for r in rows if r['IoU']!='N/A']) for k in ('precision','recall','Dice')}
        np.savetxt(folder/'confusion.csv',mat,fmt='%d',delimiter=',')
        save(folder/'scores.json',s)
    return s
