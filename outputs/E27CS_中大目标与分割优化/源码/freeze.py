"""Freeze the final shortlist before opening review outcomes. Only development tables are consulted."""
import csv,json,shutil
from settings import ROOT,WORK,ids,read,write,digest
S_SHA="177f6dd847bc13526198e11755cada6fcaa6697c3208e4294cdb1d7c920ab914"
def table(name):
    with (ROOT/name).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))
def record(base):
    def feasible(r):
        return (float(r['AP50'])>=base['AP50'] and float(r['AP75'])>=base['AP75'] and
                int(r['tp50'])>=base['tp50'] and int(r['fp50'])<=base['fp50'] and
                int(r['hit50'])>=base['hit50'] and int(r['sHit50'])==base['sHit50'])
    contenders=[r for r in table("dual_dev.csv") if feasible(r)]
    if not contenders:raise ValueError("No candidate passed the fixed development requirements")
    main=max(contenders,key=lambda r:float(r['AP50']))
    # All named modes in this bundle must use exactly the same learned modules.
    main_config=json.loads(main["config"])
    roi=main_config["roi"]
    contenders=[r for r in contenders if all(json.loads(r["config"])[k]==main_config[k] for k in ("edge","roi"))]
    precise=max(contenders,key=lambda r:float(r['AP75']))
    balance=max(contenders,key=lambda r:float(r['AP50'])+.12*float(r['AP75']))
    light=[r for r in table("roi_scores_dev.csv") if feasible(r) and int(r["epoch"])==roi]
    if not light:raise ValueError("No Lite variant at the primary checkpoint passed development checks")
    fast=max(light,key=lambda r:float(r['AP50']))
    best_mask=max([r for r in table("mask_dev.csv") if int(r["folds_better"])==4],key=lambda r:float(r['miou']))
    mask={**json.loads(best_mask["config"]),"name":"fusion","epoch":20}
    lite_config=dict(roi=int(fast["epoch"]),edge=None,mask_mix=0.,safe=False,update={k:(float(fast[k]) if k in ["amount","weight","suppress"] else fast[k]) for k in ("amount","weight","suppress","rule","gate","blend")})
    det={"S":None,"S+":main_config,"Loc":json.loads(precise["config"]),"Balance":json.loads(balance["config"]),"Lite":lite_config}
    mask_only=dict(name="guided",maps={"edge":2.,"softout":1.5},amount=0.)
    seg={"S":{"name":"S"},"S+":mask,"Loc":mask,"Balance":mask,"Lite":mask_only}
    # Each candidate is a policy on the same features. No cross-model voting.
    assert {v["roi"] for v in det.values() if v}=={roi}
    assert {v["edge"] for v in det.values() if v and v["edge"] is not None}=={main_config["edge"]}
    for key in ["BoxOnly","MaskOnly","GuideOnly","RankOnly","GeometryOnly"]:
        det[key]=None if key in ("MaskOnly","GuideOnly") else json.loads(main["config"])
        seg[key]=mask if key=="MaskOnly" else (mask_only if key=="GuideOnly" else {"name":"S"})
    det["RankOnly"]["update"]["amount"]=0.
    det["GeometryOnly"]["update"].update(weight=0.,suppress=0.)
    plans={k:dict(det=v,seg=seg[k]) for k,v in det.items()}
    for key,row in zip(("S+","Loc","Balance","Lite"),(main,precise,balance,fast)):
        plans[key]["development"]={k:float(row[k]) for k in ["AP50","AP75","fp50","tp50","hit50","sHit50"]}
        if key!="Lite":plans[key]["development"]["mIoU"]=float(best_mask["miou"])
    return plans,dict(edge=main_config["edge"],roi=roi,pixel=20)

def run():
    base=read(WORK/"ref_dev.json")
    plans,epochs=record(base)
    folder=ROOT/"增量参数"
    folder.mkdir(exist_ok=True)
    file=folder/"selection.json"
    if file.exists():raise FileExistsError("Use a new experiment directory for reselection")
    weights={}
    for name,e in epochs.items():
        src=WORK/name/f"{name}_{e:02d}.pth"
        dest=folder/src.name
        shutil.copyfile(src,dest)
        assert digest(dest)==digest(src)
        weights[name]=dict(path=src.name,sha256=digest(dest),epoch=e)
        log=ROOT/"训练记录"/name
        log.mkdir(exist_ok=True,parents=True)
        for f in ["train.json","history.csv","complete.json"]:shutil.copyfile(WORK/name/f,log/f)
    tables={p.name:dict(sha256=digest(p),count=len(table(p.name))) for p in ROOT.glob("*_dev.csv")}
    selection=dict(primary="S+",weights=weights,baseline_sha256=S_SHA,screening=tables,
                   dev_ids_sha256=digest(ROOT/"development_ids.txt"),review_ids_sha256=digest(ROOT/"review_ids.txt"),
                   selection_basis="Dev only. Require no regressions in AP50/AP75, hits, threshold 0.5 TP/FP and small hits. Primary by AP50; Loc by AP75; Balance by AP50+0.12*AP75. Pixel option improves all four dev partitions.",plans=plans)
    write(file,selection)
    (ROOT/"selection.sha256").write_text(digest(file)+"\n",encoding="ascii")
    print("LOCK",digest(file),"weights",weights)
    for k in ("S+","Loc","Balance","Lite"):print(k,plans[k])
if __name__=="__main__":run()
