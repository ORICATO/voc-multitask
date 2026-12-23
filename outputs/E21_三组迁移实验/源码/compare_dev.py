"""Dev-only controlled grid on the same global calibration across all 20 classes."""
from screen import *
def experiments(src):
    names,refs,gt=getset("development")
    base=metrics([reference(r) for r in refs],gt)
    quick("base",base)
    rows=[dict(source="C",policy="none",**base)]
    for name in src:
        fs=candidates(name,names,refs)
        cal=read(WORK/"rank"/(name+".json"))
        batch=[]
        for policy in ["independent","logistic","combined"]:
            spec={**cal,"type":policy}
            for mode in ["rank","protect"]:
                for overlap in [.48,.6]:
                    for vote in (True,False):
                        for radius in (44,64):
                            param=dict(mode=mode,radius=radius,threshold=.01,scale=.65,vote=vote,overlap=overlap,budget=6)
                            det=apply(refs,fs,spec,param)
                            row=dict(source=name,policy=policy,**param,**metrics(det,gt))
                            batch.append(row)
        shortlist=[r for r in batch if r["AP50"]>=base["AP50"] and r["AP75"]>=base["AP75"]-.003 and r["fp50"]<=base["fp50"]+3]
        best=max(shortlist or batch,key=lambda r:(r["sHit50"],r["sAP50"],r["AP50"]))
        quick(name+"/"+best["policy"],best)
        rows.extend(batch)
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",nargs="+",required=True)
    p.add_argument("--name",default="dev_refinement")
    args=p.parse_args()
    save_csv(ROOT/(args.name+".csv"),experiments(args.source))

