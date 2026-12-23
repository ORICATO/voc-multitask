from consensus import field,apply_field
from roi_screen import dev
from regions import load_results
from protocol import print_det,save_csv,ROOT,WORK,dsummary
import argparse

def configs():
    for amount,gate in [(.35,"weak"),(.5,"mix"),(.7,"adaptive"),(.9,"adaptive"),(.5,"all")]:
        for rule in ("semantic","support","agreement","iou"):
            for vote in (0.,.5,1.):
                for weight in (.2,.4):
                    yield dict(amount=amount,gate=gate,weight=weight,rule=rule,vote=vote)
def run(a):
    rows=[]
    ds,gt,cand=dev()
    base=dsummary(ds,gt)
    print_det("base",base)
    for e in a.epochs:
        pred=load_results(WORK/a.run/f"dev_{e:02d}.npz")
        bank=[field(d,r,c) for d,r,c in zip(ds,pred,cand,strict=True)]
        block=[]
        for cfg in configs():
            after=[apply_field(d,t,**cfg) for d,t in zip(ds,bank)]
            met=dsummary(after,gt)
            block.append(dict(epoch=e,**cfg,**met))
        for key in ["AP50","AP75","balance"]:
            high=max(block,key=lambda r:r[key] if key!="balance" else r["AP50"]+.13*r["AP75"]-.0004*max(0,r["fp50"]-base["fp50"]))
            print_det((e,key,{k:high[k] for k in ["amount","weight","gate","rule","vote"]}),high)
        rows+=block
        save_csv(ROOT/(a.run+"_vote_dev.csv"),rows)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,nargs="+",default=[8,12,16,20])
    p.add_argument("--run",default="roi")
    run(p.parse_args())

