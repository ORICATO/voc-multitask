"""Optional class-agnostic scoring on out-of-fold predictions. No class ID or path as a feature."""
import numpy as np
from metrics import pairs,det_result
from policy import maxima,suppress
from infer import quantize
from support import support
def features(r,move):
    box,base=support(r,None,dict(refine=move,add=.40))
    label=r['cat'];s=r['score'];u=r['source'];support0=r['support']
    same=label[:,None]==label;cross=u[:,None]!=u
    n=len(s);w,h=r['geo'][:2]
    img=(r['g']+r['l'])/2
    wh=np.maximum(1,box[:,2:]-box[:,:2])
    area=wh.prod(1)/(w*h)
    overlap=pairs(box,box)
    higher=s[:,None]<s[None,:]
    opp=overlap*same*cross
    alt=overlap*same*(~cross)*higher
    rival=overlap*(~same)*higher
    def best(arr):return arr.max(1,initial=0)
    other=best(opp*s)
    amount=best(alt*s)
    conflict=best(rival*s)
    sem=r['roi'][np.arange(n),label+1];roi=r['roi'][:,1:].max(1)
    peak=maxima(label,s)[label]
    mass=r['mass'][label]
    dist=r['offset']
    return box,np.column_stack([s,u,r['qual'],r['g'][label],r['l'][label],mass,r['peak'][label],support0,
               r['rq'],sem,roi,roi-sem,1-r['roi'][:,0],other,best(opp),amount,best(alt),conflict,
               s-peak,area,np.minimum(wh[:,0],wh[:,1])/max(w,h),np.log(wh[:,0]/wh[:,1]),
               np.abs(dist).mean(1),np.abs(dist).max(1),mass/np.maximum(.001,area),
               np.abs(s-img[label]),(s+sem+other)*.333,base,
               r['l'][label]*s,sem*support0,area*support0,np.sqrt(np.maximum(0,s*support0))])
def fit(records,gt,move):
    import lightgbm as lgb
    X=[];Y=[]
    for r,(gb,gc) in zip(records,gt):
        box,x=features(r,move)
        ib=np.column_stack([np.floor(box[:,:2]),np.ceil(box[:,2:])])
        y=(pairs(ib,gb)*(r['cat'][:,None]==gc)).max(1,initial=0)
        X.append(x);Y.append(.90*(y>=.5)+.10*np.clip((y-.4)/.5,0,1))
    dataset=lgb.Dataset(np.concatenate(X),label=np.concatenate(Y))
    booster=lgb.train(dict(objective='cross_entropy',learning_rate=.07,num_leaves=8,max_depth=4,max_bin=63,
                   min_data_in_leaf=35,lambda_l2=2.,feature_fraction=.80,num_threads=3,seed=54,verbosity=-1),dataset,num_boost_round=80)
    trees=[]
    def visit(node):
        k=len(nodes);nodes.append(None)
        if 'leaf_value' in node:nodes[k]=[0,0.,0,0,node['leaf_value']]
        else:
            assert node['decision_type']=='<='
            nodes[k]=[node['split_feature'],node['threshold'],visit(node['left_child']),visit(node['right_child']),0.]
        return k
    for tree in booster.dump_model()['tree_info']:
        nodes=[];visit(tree['tree_structure']);trees.append(nodes)
    x=np.concatenate(X)[:512]
    assert np.allclose(predict(x,trees),booster.predict(x,num_threads=3),atol=1.e-10)
    return trees
def predict(x,trees):
    val=np.zeros(len(x));i=np.arange(len(x))
    for arr in trees:
        tree=np.asarray(arr)
        # Pad paths with self-loops at leaves for vectorized, fixed-depth evaluation.
        leaf=tree[:,2]==0
        tree[leaf,2]=tree[leaf,3]=np.flatnonzero(leaf)
        nodes=np.zeros(len(x),int)
        for _ in range(4):
            q=tree[nodes]
            nodes=np.where(x[i,q[:,0].astype(int)]<=q[:,1],q[:,2],q[:,3]).astype(int)
        val+=tree[nodes,4]
    return 1/(1+np.exp(-val))
def blend(r,p,move,alpha):
    box,s=support(r,None,dict(refine=move,add=.38,verify=.25))
    return box,(1.-alpha)*s+alpha*p
def score(r,rule):
    _,x=features(r,rule['refine'])
    return blend(r,predict(x,rule['trees']),rule['refine'],rule['blend'])
def trials(folds,out):
    from protocol import table
    rows=[]
    for move in [0.,.45,.85]:
        cache=[]
        for f in folds:
            others=[z for z in folds if z!=f]
            trees=fit(sum([z.records for z in others],[]),sum([z.gt for z in others],[]),move)
            xx=[features(r,move)[1] for r in f.records]
            preds=predict(np.concatenate(xx),trees)
            cache.append(np.split(preds,np.cumsum(list(map(len,xx)))[:-1]))
        for w in (.0,.2,.4,.7,1.):
            vals=[]
            for f,ps in zip(folds,cache):
                d=[]
                for p,r in zip(ps,f.records):
                    box,sc=blend(r,p,move,w)
                    c=r['cat'];score0=suppress(box,sc,c,.56,1.)
                    ix=np.argsort(-score0,kind='stable')
                    ix=ix[score0[ix]>.002]
                    d.append(quantize(np.column_stack([box[ix],c[ix],score0[ix]]),tuple(r['geo'][1::-1])))
                vals.append([det_result(d,f.gt,t)[0].mean() for t in (.5,.75)])
            avg=np.mean(vals,axis=0)
            print('refine / blend',move,w,'mean 50/75',*(round(x*100,3) for x in avg),'folds',*[round(x[0]*100,3) for x in vals],flush=True)
            rows.append(dict(move=move,blend=w,AP50=avg[0],AP75=avg[1],**{f'fold{f.fold}':x[0] for f,x in zip(folds,vals)}))
    table(out/'ranker.csv',rows)
if __name__=='__main__':
    import sys
    from protocol import WORK
    from calibrate import Cache
    trials([Cache(WORK/a) for a in sys.argv[2:]],WORK/sys.argv[1])
