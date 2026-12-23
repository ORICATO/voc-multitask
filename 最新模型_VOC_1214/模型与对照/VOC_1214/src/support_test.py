"""Fixed scoring ablations on cached development predictions."""
import itertools,sys,time
import numpy as np
from protocol import WORK,table
from metrics import det_result,f1
from calibrate import Cache,options
from policy import detect,image_scores
def rules():
    return [dict(options(),image_method='balanced',box_method='support',refine=refine,verify=verify,add=add,
                 vote=vote,nms=nms,discount=discount)
            for refine,verify,add,vote,nms,discount in [
            (0.,0.,0.,False,.56,0.),(0.,0.,0.,False,.50,1.3),(0.,.35,0.,False,.50,1.3),
            (.45,0.,0.,False,.50,1.3),(.45,.35,0.,False,.50,1.3),(.85,.35,0.,False,.50,1.3),
            (.45,.35,.50,False,.50,1.3),(.45,.35,.50,True,.50,1.3),
            (.45,.70,.50,True,.50,1.3),(.85,.35,.50,True,.50,1.3),
            (0.,.35,.50,True,.50,1.3),(0.,.35,.50,False,.50,1.3),
            (.45,.35,.50,False,.58,.5),(.45,.35,.50,False,.45,2.4)]]
def probe(f):
    print(f.path,flush=True)
    stats=[]
    for im in ['core','local','fixed','balanced','simple_joint']:
        p=f.scores(dict(image_method=im))
        row=dict(method=im,**{str(t):float(f1(p>=t,f.y).mean()) for t in (.32,.38,.44,.50,.56)})
        print(im,[round(z*100,2) for z in list(row.values())[1:]],flush=True)
        stats.append(row)
    table(f.path/'image_options.csv',stats)
    rows=[]
    for i,pol in enumerate(rules()):
        pred=[detect(r,None,pol)[0] for r in f.records]
        ap=det_result(pred,f.gt)[0].mean()
        ap75=det_result(pred,f.gt,.75)[0].mean()
        print(i,round(ap*100,3),round(ap75*100,3),flush=True)
        rows.append(dict(index=i,**pol,AP50=ap,AP75=ap75))
    table(f.path/'support_options.csv',rows)
if __name__=='__main__':
    for s in sys.argv[1:]:probe(Cache(WORK/s))
