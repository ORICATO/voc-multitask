"""Merge independent geometry estimates from mask patches and shared feature regions."""
import numpy as np
from consensus import field,apply_field
def dual(d,r,c,e,cfg):
    t=field(d,r,c)
    assert np.array_equal(e["index"],t["index"])
    w=cfg['mask_mix']
    if w:
        b=d["boxes"][t["index"]]
        wh=np.maximum(1,b[:,2:]-b[:,:2])
        difference=(np.abs(e["corrected"]-t["corrected"])/np.column_stack([wh,wh])).mean(1)
        if cfg.get("safe",False):
            # Less coordinate movement when the class-agnostic regressors strongly disagree.
            scale=1./(1.+6.*difference[:,None])
        else:scale=1.
        t["corrected"]=b+scale*((1-w)*t["corrected"]+w*e["corrected"]-b)
    return apply_field(d,t,**cfg["update"])

def screen():
    from settings import WORK,ROOT
    from protocol import dsummary,print_det,save_csv
    from roi_screen import dev
    from box_study import predict_dev
    from regions import load_results
    import json
    ds,gt,cands=dev()
    edge=dict(predict_dev(ds,"edge",[8,12]))
    rows=[]
    for epoch in [12,16,20]:
        pred=load_results(WORK/"roi"/f"dev_{epoch:02d}.npz")
        group=[]
        for edge_ep in (8,12):
            for amount,gate in ((.35,"weak"),(.5,"weak"),(.65,"adaptive"),(.90,"adaptive")):
                for w in (.35,.65):
                    for check in (False,True):
                        cfg=dict(roi=epoch,edge=edge_ep,mask_mix=w,safe=check,
                            update=dict(amount=amount,gate=gate,weight=.2,rule="semantic",suppress=1.5,blend="geometric"))
                        adj=[dual(d,r,c,e,cfg) for d,r,c,e in zip(ds,pred,cands,edge[edge_ep],strict=True)]
                        group.append(dict(config=json.dumps(cfg),**dsummary(adj,gt)))
        for key in ["AP50","AP75"]:
            high=max(group,key=lambda r:r[key])
            print_det(high["config"],high)
        rows+=group
    save_csv(ROOT/"dual_dev.csv",rows)
if __name__=="__main__":screen()

