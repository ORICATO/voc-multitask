"""Only the 157 development images. No access to the second part during recipe design."""
import sys
import numpy as np
from measure import getset,cached,overlaps,area512,NAMES,reference
from suppression import select_boxes
from fusion import mask_ratio
def inspect(version,names,refs,gs):
    print(version)
    recall=np.zeros(4,dtype=int)
    total=0;fp=[]
    for sid,ref,g in zip(names,refs,gs):
        y=g["labels"]
        p=cached(version,sid)
        b,l,s=[p[k] for k in ("boxes","labels","scores")]
        ix=area512(b,g["shape"])<48**2
        b,l,s=b[ix],l[ix],s[ix]
        iou=overlaps(g["boxes"],b)*(l[None,:]==y[:,None])
        pick=select_boxes(b,s,l,.5,limit=40)[0]
        hit=iou[:,pick].max(axis=0,initial=0)>=.50
        fp.extend(s[pick[~hit]])
        for i in np.flatnonzero(area512(g["boxes"],g["shape"])<32**2):
            c=y[i]
            scores=s*(iou[i]>=.5)
            k=scores.argmax() if len(scores) else 0
            keep=scores[pick].max(initial=0)
            orig=overlaps(g["boxes"][[i]],ref["boxes"])[0]*(ref["labels"]==c)
            before=ref["scores"][orig>=.5].max(initial=0)
            n=mask_ratio(ref["mask"],g["boxes"][[i]],y[[i]])[0]
            print(sid,NAMES[c-1],"cls",round(float(ref['confidence'][c-1]),2),"mask",round(float(n),2),"base",round(float(before),3),"rawMax",round(float(scores.max(initial=0)),3),"nms",round(float(keep),3),"iou",round(float(iou[i].max(initial=0)),2))
            recall+=np.array([scores.max(initial=0)>0,keep>0,keep>=.1,keep>=.25])
            total+=1
    print(version,"hit",recall,total,"FP@.05/.1/.25/.50",[(np.array(fp)>=v).sum().item() for v in (.05,.1,.25,.5)])
if __name__=="__main__":
    names,refs,gs=getset("development")
    for version in sys.argv[1:]:
        inspect(version,names,refs,gs)
