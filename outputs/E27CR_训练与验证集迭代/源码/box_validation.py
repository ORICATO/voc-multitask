"""Final development control: use region-foreground confidence to audit detection ranking."""
from rstudy import *
from stability import det_config
from transfer import context,merge,reduce_dense
from measure import metrics
import csv

def guard():
    with (ROOT/"guard_dev.csv").open(encoding="utf-8-sig") as src:
        grid=list(csv.DictReader(src))
    b=read(WORK/"ref_dev.json")
    eligible=[r for r in grid if int(r["folds_up"])==4 and int(r["fp25"])<=b["fp25"] and int(r["fp50"])<=b["fp50"] and
              int(r["tp50"])>=b["tp50"] and int(r["tp25"])>=b["tp25"] and int(r["sHit50"])>=b["sHit50"] and
              float(r["AP50"])>b["AP50"] and float(r["AP75"])>b["AP75"] and int(r["hit50"])>b["hit50"]]
    return eligible
def box_evidence(d,f):
    overlap=overlaps(d["boxes"],f["boxes"])*(d["labels"][:,None]==f["labels"])
    q=(overlap*f["quality"][:,0]).max(1,initial=0)
    p=(overlap*f["quality"][:,1]).max(1,initial=0)
    fg=(f["mask_logits"]>0.).mean((1,2))
    filled=(overlap*np.sqrt(np.minimum(1,fg/.20))).max(1,initial=0)
    return dict(quality=q,valid=p,mask=filled,combined=(q+p+filled)/3.)
def rank(d,fields,shape,cfg):
    if not cfg:return d
    q=fields[cfg["signal"]]
    allowed=(area512(d["boxes"],shape)>=64**2)&(d["scores"]>=.055)
    s=d["scores"].astype(float)
    if cfg["kind"]=="scale":
        adjusted=s*((.15+.85*q)/.75)**cfg['amount']
    elif cfg["kind"]=="odds":
        factor=np.exp(cfg["amount"]*3.*(q-.60))
        adjusted=s*factor/(1-s+s*factor)
    else:adjusted=s*((.15+.85*q).clip(.05,1))**cfg['amount']
    s[allowed]=adjusted[allowed].clip(0,1)
    order=np.argsort(-s,kind="stable")
    return dict(boxes=d["boxes"][order],labels=d["labels"][order],scores=s[order])
def run():
    ns,ds,gt=dev_set()
    valid=guard()
    choice=max(valid,key=lambda r:float(r['AP50']))
    assert int(choice['epoch'])==24
    dense=[reduce_dense(bank("dense24",n)) for n in ns]
    cfg=det_config(choice)
    result=[merge(d,p,context(d,p),**cfg) for d,p in zip(ds,dense)]
    fields=[box_evidence(d,bank("focus20",n)) for d,n in zip(result,ns)]
    base=metrics(result,gt)
    print("locked detector control",cfg,base["AP50"],base["AP75"],flush=True)
    rows=[]
    def parts(predictions):
        return np.array([ap_for_boxes([predictions[i] for i in ix],[gt[i] for i in ix]).mean() for ix in np.array_split(np.arange(len(ns)),4)])
    prior=parts(result)
    for signal in fields[0]:
        for mode in ("scale","odds","dampen"):
            for w in (.1,.25,.5):
                setting=dict(signal=signal,kind=mode,amount=w)
                preds=[rank(d,f,g["shape"],setting) for d,f,g in zip(result,fields,gt)]
                diff=parts(preds)-prior
                rows.append(dict(**setting,**metrics(preds,gt),folds_up=int((diff>0).sum()),worst=min(diff)))
    save_csv(ROOT/"box_validation_dev.csv",rows)
    for r in sorted(rows,key=lambda a:-a["AP50"])[:5]:
        print(*[r[k] for k in ("kind","signal","amount","AP50","AP75","fp25","fp50","tp50","folds_up")])
if __name__=="__main__":run()

