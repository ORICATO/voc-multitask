"""Persist the three train-only deltas and development-only selection before review."""
import csv,shutil,json
from rstudy import *
from box_validation import guard
from stability import det_config

def archive():
    protocol()
    folder=ROOT/"增量"
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"selection.json"
    if file.exists():raise FileExistsError("Selection already fixed. Start in an independent folder.")
    pool=guard()
    choice=max(pool,key=lambda r:float(r['AP50']))
    de=int(choice["epoch"]);primary=det_config(choice)
    if de!=24:
        raise ValueError("New development winner requires fresh training-only mask-proposal caches before comparison.")
    loc=max((r for r in pool if int(r["epoch"])==de),key=lambda r:float(r['AP75']))
    with (ROOT/"contour_dev.csv").open(encoding="utf-8-sig") as src:
        eligible=[r for r in csv.DictReader(src) if int(r["folds_up"])==4]
    seg=max(eligible,key=lambda r:float(r["miou"]))
    params={"kind":seg["kind"],**{k:float(seg[k]) for k in ("weight","vote","bias")}}
    original=dict(primary,move=0.,strength=0.,reliability=0.,supply=0.)
    templates={
      "S+":(None,None),
      "Add":(dict(original,supply=primary["supply"]),None),
      "Align":(dict(original,move=primary["move"]),None),
      "Rank":(dict(original,strength=primary["strength"],reliability=primary["reliability"]),None),
      "AddAlign":(dict(primary,strength=0.,reliability=0.),None),
      "Det":(primary,None),
      "Prototype":(None,dict(params,weight=0.)),
      "Local":(None,dict(params,vote=0.)),
      "Mask":(None,params),
      "R":(primary,params),
      "Loc":(det_config(loc),params)
    }
    weights={}
    for name,e in [("dense",de),("context",20),("focus",20)]:
        src=WORK/name/f"{name}_{e:02d}.pth"
        dst=folder/src.name
        if not dst.exists():shutil.copyfile(src,dst)
        assert digest(src)==digest(dst)
        weights[name]=dict(path=dst.name,sha256=digest(dst),epoch=e)
        logs=ROOT/"训练记录"/name
        logs.mkdir(exist_ok=True,parents=True)
        for f in ["history.csv","train.json","complete.json"]:
            shutil.copyfile(WORK/name/f,logs/f)
        assert read(logs/'train.json')['train_ids_hash']==LISTS['train']
    sources={f.name:dict(sha256=digest(f),rows=len(list(csv.DictReader(f.open(encoding="utf-8-sig"))))) for f in ROOT.glob("*_dev.csv") if f.name not in ("early_dev.csv","first_dev.csv")}
    obj=dict(baseline=SHA,primary="R",splits=LISTS,weights=weights,dev_tables=sources,
        selection="Guard grid: higher dev AP50, AP75 and hits than S+, AP50 up in 4 development quarters, no fewer small hits, preserve or improve TP and FP at 0.25 and 0.50. Select highest AP50. Loc maximizes AP75 with same checkpoint. Mask maximizes mIoU with four positive quarters. No new classification rule.",
        dev=dict(detector={k:float(choice[k]) for k in ("AP50","AP75","hit50","hit75","fp25","tp25","fp50","tp50","worst")},
                 segmentation=float(seg["miou"]),feasible=len(pool)),
        recipes={name:dict(det=d,mask=m) for name,(d,m) in templates.items()})
    write(file,obj)
    (ROOT/"selection.sha256").write_text(digest(file)+"\n",encoding="ascii")
    print("LOCK",digest(file),obj['dev'],weights,flush=True)
    for k in ["R","Loc"]:print(k,obj["recipes"][k])
if __name__=="__main__":archive()

