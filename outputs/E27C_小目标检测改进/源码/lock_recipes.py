"""Only read 157-image development scores; save a primary, conservative and controlled comparisons."""
from pathlib import Path
import csv,shutil
from settings import read,write,ROOT,WORK,digest
from scale_score import models_for
from checkpoint_id import SHA256

def params(r):
    return dict(mode=r["mode"],radius=int(r["radius"]),threshold=float(r["threshold"]),scale=float(r["scale"]),
                vote=r["vote"]=="True",overlap=float(r["overlap"]),budget=int(r["budget"]))
def main():
    rows=[];tables={}
    for name in ("dev_v1","dev_v2","dev_scale"):
        f=ROOT/(name+".csv");tables[name]=digest(f)
        with f.open(encoding="utf-8-sig") as src:
            base,*more=csv.DictReader(src)
            rows.extend(more)
    def stable(r):
        return float(r["AP50"])>=float(base["AP50"]) and float(r["AP75"])>=float(base["AP75"]) and int(r["fp50"])<=int(base["fp50"])+3 and int(r["others"])>=int(base["others"])
    def preference(r):
        return int(r["sHit50"]),float(r["sAP50"]),float(r["AP50"])
    good=[r for r in rows if stable(r) and r['source'].startswith('p2')]
    best=max(good,key=preference)
    safe=max([r for r in good if r["mode"]=="protect" and int(r["fp50"])<=int(base["fp50"]) and int(r["fp25"])<=int(base["fp25"])],key=preference)
    loc=max(good,key=lambda r:(int(r["sHit50"]),int(r["sHit75"]),float(r["AP75"]),float(r["AP50"])))
    plans={"S":best,"T":safe,"L":loc}
    for control,source,method in [("raw","raw","independent"),("up2","up2","independent"),("P2",best["source"],"independent"),("regular",best["source"],"combined")]:
        plans[control]=next(r for r in rows if r["source"]==source and r["policy"]==method and params(r)==params(best))
    out=ROOT/"模型参数"
    out.mkdir(exist_ok=True)
    file=out/"locked.json"
    assert not file.exists()
    artifacts={};specs={}
    for name,r in plans.items():
        src=r["source"];policy=r["policy"]
        if src.startswith("p2"):
            folder,ep=src.rsplit("_",1)
            head=WORK/folder/("micro_"+ep+".pth")
            dst=out/(src+".pth")
            if not dst.exists():shutil.copyfile(head,dst)
            assert digest(head)==digest(dst)
            artifacts[src]=digest(dst)
        specs[name]=dict(source=src,method=policy,params=params(r),ranking=models_for(src,policy),
                         dev={k:float(r[k]) for k in ("AP50","AP75","sHit50","sHit75","sAP50","fp25","fp50")})
        print(name,src,policy,params(r))
    write(file,dict(primary="S",epoch27=SHA256,config=digest(ROOT/"C.json"),review_count=158,dev_count=157,
                    dev_ids=digest(ROOT/"development_ids.txt"),review_ids=digest(ROOT/"review_ids.txt"),
                    tables=tables,grid_count=len(rows),selection="No drops in dev mAP50, mAP75 or non-small matches; at most 3 additional FP at 0.50. Prioritize small hits, small AP50, global AP50 in order. T protects scores and limits FP. L prioritizes localization.",weights=artifacts,plans=specs))
    (ROOT/"frozen.sha256").write_text(digest(file)+"\n",encoding="ascii")
    print("locked",digest(file))
if __name__=="__main__":main()
