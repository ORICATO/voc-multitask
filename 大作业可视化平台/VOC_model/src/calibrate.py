"""Tune only class-independent parameters on out-of-fold predictions from development folds 0..2."""
import argparse, itertools, time
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import WORK,ROOT,save,read,sha,split,targets,paths,load,idsha,annotation,table
from policy import fit_image,fit_box,BASE_RULE,image_scores,detect,raw_scores,suppress
from infer import quantize
from metrics import f1,det_result,confusion,ious,report
from segment import fields,compose

class Cache:
    def __init__(self,path):
        self.path=path
        self.meta=read(self.path/'meta.json')
        self.fold=self.meta['fold']
        assert self.fold in (0,1,2)
        _,self.ids=split(self.fold)
        assert idsha(self.ids)==self.meta['images']
        self.records=[self.read(i) for i in self.ids]
        self.y=targets(self.ids);self.gt=[annotation(i)[1:] for i in self.ids]
    def read(self,sid):
        with np.load(self.path/(sid+'.npz'),allow_pickle=False) as rec:
            return {k:rec[k] for k in rec.files if k not in ('seg','aux','lm')}
    def maps(self,sid,r):
        with np.load(self.path/(sid+'.npz'),allow_pickle=False) as rec:
            return dict(r,seg=rec['seg'],lm=rec['lm'].astype(np.float32))
    def scores(self,pol):
        return np.stack([image_scores(r,pol) for r in self.records])
def make(folders,pol):
    records=sum([f.records for f in folders],[])
    y=np.concatenate([f.y for f in folders])
    gt=sum([f.gt for f in folders],[])
    rule=dict(pol)
    if rule['image_method']=='learned':rule['image']=fit_image(records,y)
    if rule['box_method']=='learned':rule['box']=fit_box(records,gt,rule)
    if rule['box_method']=='rank':
        from ranker import fit
        rule['trees']=fit(records,gt,rule['refine'])
    return rule
def options():
    return dict(BASE_RULE,image_method='learned',box_method='learned',bias=.1,mask=1.5,penalty=1.5)
def printrow(name,row):
    print(name,*[(k,round(float(z),5) if isinstance(z,(float,np.floating)) else z) for k,z in row.items()],flush=True)
def choose_image(folds,out,extend=False):
    rows=[]
    for kind in ('core','local','balanced','fixed','simple_joint','learned'):
        probs=[];ys=[]
        for f in folds:
            rule=make([z for z in folds if z!=f],dict(options(),image_method=kind,box_method='fixed'))
            probs.append(f.scores(rule));ys.append(f.y)
        for t in ((.38,.44,.50,.56,.62,.68) if extend else (.38,.44,.50,.56)):
            vals=[float(f1(p>=t,y).mean()) for p,y in zip(probs,ys)]
            pooled=f1(np.concatenate(probs)>=t,np.concatenate(ys)).mean()
            rows.append(dict(image_method=kind,threshold=t,pooled=pooled,avg=np.mean(vals),worst=min(vals),
                             objective=.6*pooled+.3*np.mean(vals)+.1*min(vals)-.005*abs(t-.46),
                             **{f'fold{f.fold}':x for f,x in zip(folds,vals)}))
    table(out/'classification_search.csv',rows)
    best=max(rows,key=lambda r:r['objective']);printrow('image',best)
    return dict(options(),image_method=best['image_method'],threshold=best['threshold'])
def choose_detect(folds,out,pol):
    rows=[]
    for kind,move in itertools.product(('fixed','learned'),(0.,.50,.85,1.)):
        base=dict(pol,box_method=kind,move=move)
        cached=[]
        for f in folds:
            rule=make([z for z in folds if z!=f],base)
            cached.append([(*raw_scores(r,p,rule),r['cat'],tuple(r['geo'][1::-1])) for r,p in zip(f.records,f.scores(rule))])
        for nms,dis in itertools.product((.45,.54,.63),(.0,1.6)):
            scores=[];strict=[]
            for f,records in zip(folds,cached):
                det=[]
                for box,s,c,shape in records:
                    sc=suppress(box,s,c,nms,dis)
                    order=np.argsort(-sc,kind='stable')
                    ii=order[sc[order]>=base['min_score']]
                    det.append(quantize(np.column_stack([box,c,sc])[ii],shape))
                scores.append(float(det_result(det,f.gt)[0].mean()))
                strict.append(float(det_result(det,f.gt,.75)[0].mean()))
            rows.append(dict(box_method=kind,move=move,nms=nms,discount=dis,avg=np.mean(scores),AP75=np.mean(strict),worst=min(scores),
                        objective=.8*np.mean(scores)+.13*min(scores)+.07*np.mean(strict),
                        **{f'fold{f.fold}':x for f,x in zip(folds,scores)}))
    table(out/'detection_search.csv',rows)
    best=max(rows,key=lambda z:z['objective']);printrow('box',best)
    return dict(pol,**{k:best[k] for k in ('move','nms','discount','box_method')})
def choose_support(folds,out,pol):
    from support_test import rules
    rows=[];variants=rules()
    for i,base in enumerate(variants):
        scores=[];strict=[]
        for f in folds:
            det=[detect(r,None,base)[0] for r in f.records]
            scores.append(float(det_result(det,f.gt)[0].mean()))
            strict.append(float(det_result(det,f.gt,.75)[0].mean()))
        rows.append(dict(index=i,avg=np.mean(scores),AP75=np.mean(strict),worst=min(scores),
                     objective=.80*np.mean(scores)+.13*min(scores)+.07*np.mean(strict),
                     **{f'fold{f.fold}':x for f,x in zip(folds,scores)},
                     **{f'strict{f.fold}':x for f,x in zip(folds,strict)}))
    table(out/'support_search.csv',rows)
    best=max(rows,key=lambda z:z['objective']);printrow('support',best)
    rule=variants[best['index']]
    return dict(pol,**{k:rule[k] for k in ('box_method','verify','refine','add','vote','nms','discount')})
def mask_grid(fold,pol,grid,device):
    import torch
    # Compare only pixels where one of the tested adjustments could affect the winner.
    # This computes the same full-resolution confusion matrix for every grid point.
    with torch.inference_mode():
        total=torch.zeros((len(grid),441),device=device,dtype=torch.long)
        params=torch.tensor(grid,device=device,dtype=torch.float32)
        for sid,rec in zip(fold.ids,fold.records):
            r=fold.maps(sid,rec)
            with Image.open(paths(sid)[2]) as im:y=torch.as_tensor(np.array(im),device=device).long().flatten()
            p=image_scores(r,pol);_,det,idx=detect(r,p,pol)
            z,e,prior=fields(r,p,det,idx,device)
            keep=y!=255
            z=z.flatten(1);e=e.flatten(1)
            lo=z.clone();hi=z.clone()
            lo[1:]+=params[:,0].min()-params[:,1].max()*(1-prior.view(-1,1)).square()+params[:,2].min()*e
            hi[1:]+=params[:,0].max()-params[:,1].min()*(1-prior.view(-1,1)).square()+params[:,2].max()*e
            top,at=lo.max(0)
            hi.scatter_(0,at[None],-torch.inf)
            stable=(top>hi.amax(0))&keep
            total+=torch.bincount(y[stable]*21+at[stable],minlength=441)
            k=keep&~stable
            uncertain=z[:,k];positive=e[:,k];cls=(1.-prior.view(-1,1)).square()
            for j in range(0,len(grid),6):
                a=params[j:j+6]
                x=uncertain[None].expand(len(a),-1,-1).clone()
                x[:,1:]+=a[:,0,None,None]-a[:,1,None,None]*cls+a[:,2,None,None]*positive
                ids=x.argmax(1)+21*y[k]+441*torch.arange(len(a),device=device)[:,None]
                total[j:j+len(a)]+=torch.bincount(ids.flatten(),minlength=441*len(a)).reshape(len(a),441)
        return total.cpu().numpy().reshape(len(grid),21,21)
def choose_mask(folds,out,pol,device,extend=False):
    grid=list(itertools.product((-.6,0.,.6,1.2),(0.,2.,4.),(0.,1.5,3.)))
    if extend:grid=list(itertools.product((-1.2,-.6,.0,.6),(2.,4.,6.,8.),(1.5,3.,4.5,6.)))
    mats=[]
    for f in folds:
        rule=make([z for z in folds if z!=f],pol)
        mats.append(mask_grid(f,rule,grid,device))
        save(out/f'mask_fold{f.fold}.json',dict(grid=grid,confusions=mats[-1]))
    rows=[]
    for k,(b,p,m) in enumerate(grid):
        vals=[np.nanmean(ious(mat[k])) for mat in mats]
        merged=np.nanmean(ious(sum(mat[k] for mat in mats)))
        rows.append(dict(bias=b,penalty=p,mask=m,avg=np.mean(vals),pooled=merged,worst=min(vals),
                         objective=.5*np.mean(vals)+.4*merged+.1*min(vals)-.0001*abs(b),
                         **{f'fold{f.fold}':x for f,x in zip(folds,vals)}))
    table(out/'segmentation_search.csv',rows)
    best=max(rows,key=lambda v:v['objective']);printrow('mask',best)
    return dict(pol,**{k:best[k] for k in ('bias','penalty','mask')})
def check(fold,pol,out,device):
    preds=[];det=[];mat=[]
    for sid,rec in zip(fold.ids,fold.records):
        r=fold.maps(sid,rec)
        with Image.open(paths(sid)[2]) as im:y=np.array(im)
        p=image_scores(r,pol);a,b,idx=detect(r,p,pol)
        m=compose(fields(r,p,b,idx,device),pol)
        preds.append(p>=pol['threshold']);det.append(a);mat.append(confusion(m,y))
    return report(fold.y,np.stack(preds),fold.gt,det,np.stack(mat),out)
def main(a):
    folders=[Cache(WORK/z) for z in a.caches]
    assert len(set(f.fold for f in folders))==len(folders)>=2
    assert len(set(f.meta['side'] for f in folders))==1
    out=WORK/a.run;out.mkdir(parents=True,exist_ok=True)
    save(out/'inputs.json',dict(paths=a.caches,meta=[f.meta for f in folders]))
    rule=choose_image(folders,out,a.extend)
    if a.rank:
        rule=dict(rule,box_method='rank',refine=.45,blend=.20,nms=.56,discount=1.)
    else:
        rule=choose_detect(folders,out,rule) if a.alternate else choose_support(folders,out,rule)
    save(out/'before_seg.json',rule)
    if not a.no_seg:rule=choose_mask(folders,out,rule,a.device,a.extend)
    rule['side']=folders[0].meta['side']
    save(out/'recipe.json',rule)
    for f in folders:
        cross=make([z for z in folders if z!=f],rule)
        stats=check(f,cross,out/f'fold{f.fold}',a.device)
        printrow('fold'+str(f.fold),{k:stats[k] for k in ('F1','AP50','AP75','mIoU','mean')})
    save(out/'policy.json',make(folders,rule))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('caches',nargs='+')
    p.add_argument('--no-seg',action='store_true');p.add_argument('--device',default='cuda')
    p.add_argument('--alternate',action='store_true')
    p.add_argument('--rank',action='store_true')
    p.add_argument('--extend',action='store_true')
    main(p.parse_args())
