"""Calibrate global fusion, per-class F1 thresholds, common quality and mask parameters, development only."""
from copy import deepcopy
import itertools,time,json
import numpy as np
import torch
from rstudy import protocol,ids,ROOT,WORK,image_path,foreground,annotation,mask_scores,seg_target,save_csv,write,read,average_f1,ap_for_boxes,ZH
from abc_model import student
from settings import original_policy,digest
from inference import preprocess,extract_batch,prepare,spatial_map,change_logits,segment_logits
from class_policy import routed_score
from cache_raw import geo_from
from fusion import decode,class_features
from quality import extract_quality
from det_screen import apply_detection
from components import component_info,integrate
from align_boxes import aligned
from branch_search import blend_detections

def classification(rows,names,config):
    info=[class_features(q,decode(q)) for q in rows]
    x={k:np.stack([f[k] for f in info]) for k in info[0]}
    loc={'peak':np.stack([r['local']['peak'] for r in rows])}
    truth=foreground(names)
    options=[]
    base=config['classification']
    for w,c,p,m in itertools.product([.35,.20,.50],[38.,32.,26.,44.],[.2,.1,.3],[.2,.35,.5]):
        rule=deepcopy(base)
        rule['rules'][0].update(weight=w,center=c)
        rule['rules'][0]['base'].update(image=p,supported=m)
        a=routed_score(x,loc,rule)
        f1=average_f1(a>=.55,truth)
        options.append(dict(weight=w,center=c,image=p,supported=m,F1=f1.mean(),config=json.dumps(rule)))
    best=max(options,key=lambda o:o["F1"])
    rule=json.loads(best["config"])
    scores=routed_score(x,loc,rule)
    t=np.array(sorted(range(8,33),key=lambda j:(abs(j-22),j)))/40.
    mat=average_f1(scores[None]>=t[:,None,None],truth)
    cut=t[mat.argmax(0)]
    rule['thresholds']=cut.tolist()
    config['classification']=rule
    save_csv(ROOT/'shared_class_dev.csv',options)
    save_csv(ROOT/'thresholds_dev.csv',[dict(category=c,A_threshold=base['thresholds'][j],C0_threshold=cut[j],
        positive=int((truth[:,j]==1).sum()),shared_F1=mat[0,j],calibrated_F1=mat[:,j].max()) for j,c in enumerate(ZH)])
    print("class",best['F1'],mat.max(0).mean(),rule,flush=True)
    return mat.max(0).mean()

def detector(rows,names,config):
    gt=[annotation(n) for n in names]
    options=[]
    for nms,thr in itertools.product([.45,.50,.40],[.025,.05]):
        terms=[extract_quality(q,nms,thr) for q in rows]
        for vote in [10,7,0]:
            combos=[(.75,.15,.2),(.5,.15,.2),(.75,.30,.1)]
            for a,image,density in combos:
                recipe=dict(vote=vote,spec=[a,.25,image,density,0.0,"none",False],nms=nms,threshold=thr)
                dets=[apply_detection(t,recipe) for t in terms]
                # For zero component coordinate correction/supply only overlaps affect scores.
                infos=[component_info(q['mask'],d,q['p']) for q,d in zip(rows,dets)]
                for gain in [.25,.0]:
                    recipe["component"]=[gain,0.,0.,.4]
                    aligned_input=[integrate(d,i,recipe['component']) if gain else d for d,i in zip(dets,infos)]
                    ordered=[blend_detections({0:v},[0]*20) for v in aligned_input]
                    for shrink in [.98,1.,.96]:
                        adj=[aligned(d,g['shape'],[shrink]*20) for d,g in zip(ordered,gt)]
                        v=ap_for_boxes(adj,gt).mean()
                        options.append(dict(nms=nms,threshold=thr,vote=vote,mask=a,image=image,density=density,gain=gain,scale=shrink,AP50=v,recipe=json.dumps(recipe)))
        print('det',nms,thr,max(v['AP50'] for v in options),flush=True)
    top=max(options,key=lambda v:v['AP50'])
    config["detection"].update(recipes=[json.loads(top['recipe'])],scales=[top["scale"]]*20)
    save_csv(ROOT/'shared_det_dev.csv',options)
    print("detector",top,flush=True)
    return top["AP50"]

def semantic(rows,names,config):
    device='cuda'
    candidates=list(itertools.product([10.,6.,14.],[1.,.5,1.5],[-1.2,-.6,0.],[-1.25,-.25,-2.25]))
    mats=np.zeros((len(candidates),len(rows),21,21),np.int64)
    for i,(r,n) in enumerate(zip(rows,names,strict=True)):
        geo=geo_from(r)
        det=decode(r)
        det.update(class_probabilities=r["p"],mask=r['mask'])
        ctx=prepare({k:torch.as_tensor(v,device=device) for k,v in det.items()},torch.as_tensor(r['logits'],device=device),geo)
        spatial=spatial_map(r['class_map'].to(device),geo)
        target=seg_target(n).astype(np.int32).reshape(-1);ok=target!=255;y=target[ok]*21
        store=[];key=None
        for j,(amount,boost,w,bg) in enumerate(candidates):
            if key!=(amount,boost):
                key=amount,boost
                prm=dict(config["segmentation"],penalty=amount,boost=boost)
                z=segment_logits(ctx,prm)
            upd=change_logits(z,spatial,None,None,(w,0.,bg))
            store.append(upd.argmax(0).byte())
            if (j+1)%12==0 or j+1==len(candidates):
                off=j+1-len(store)
                for k,v in enumerate(torch.stack(store).cpu().numpy()):
                    mats[off+k,i]=np.bincount(y+v.reshape(-1)[ok],minlength=441).reshape(21,21)
                store=[]
        if i%50==0:print("seg",i,flush=True)
    scores=mask_scores(mats.sum(1))[0]
    options=[dict(penalty=a,boost=b,weight=w,bg=bg,mIoU=scores[j]) for j,(a,b,w,bg) in enumerate(candidates)]
    pick=options[int(np.argmax(scores))]
    save_csv(ROOT/'shared_seg_dev.csv',options)
    config["segmentation"].update(penalty=pick["penalty"],boost=pick['boost'])
    config['spatial']=[pick["weight"],0.,pick["bg"]]
    print('mask',pick,flush=True)
    return pick['mIoU']

@torch.inference_mode()
def run():
    protocol()
    path=ROOT/"C0.json"
    assert not path.exists()
    names=ids('development')
    model=student('cuda');start=time.monotonic();rows=[]
    for i in range(0,len(names),4):
        batch=[preprocess(image_path(j),512) for j in names[i:i+4]]
        raw=extract_batch(model,batch)
        for r in raw:r["class_map"]=r["class_map"].cpu()
        rows.extend(raw)
    cfg=original_policy()
    f=classification(rows,names,cfg);d=detector(rows,names,cfg);s=semantic(rows,names,cfg)
    write(path,cfg)
    write(ROOT/'C0_dev.json',dict(macro_f1=f,AP50=d,mIoU=s,mean=(f+d+s)/3,hash=digest(path),dev=digest(ROOT/'development_ids.txt')))
    print("C0",f,d,s,(f+d+s)/3,time.monotonic()-start,flush=True)
if __name__=="__main__":run()
