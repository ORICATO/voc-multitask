"""Only development scores select C's stages. Frozen rules in 实验设计.md."""
import argparse,csv,json
from pathlib import Path
from settings import ROOT,WORK,ids,read,write,digest,plan,original_policy
from scale_score import models_for
from checkpoint_id import SHA256

def table(file):
    with (ROOT/file).open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))
def record(name,d,files):
    path=ROOT/(name+".json")
    assert not path.exists(),path
    d['config_files']={f:digest(ROOT/f) for f in files}
    d['train_sha']=digest(ROOT/'train_ids.txt')
    d['dev_sha']=digest(ROOT/'development_ids.txt')
    d['body']=SHA256
    write(path,d)
    print(name,digest(path),d['epochs'],d.get('checks'),flush=True)
def small():
    options=[];files=['dev_v1.csv','dev_v2.csv','dev_scale.csv']
    for f in files:
        base,*pool=table(f)
        options.extend([r for r in pool if r["source"].startswith("p2")])
    def flags(r):
        return {k:float(r[k])>=float(base[k]) for k in ("AP50","AP75","others")}|{"fp50":int(r["fp50"])<=int(base["fp50"])+3}
    win=max(options,key=lambda r:(sum(flags(r).values()),int(r["sHit50"]),float(r["sAP50"]),float(r["AP50"])))
    mode=win["policy"];src=win["source"]
    setting=dict(mode=win["mode"],radius=int(win["radius"]),threshold=float(win["threshold"]),scale=float(win["scale"]),
                 vote=win["vote"]=="True",overlap=float(win["overlap"]),budget=int(win["budget"]))
    cfg=dict(source=src,method=mode,params=setting,ranking=models_for(src,mode))
    dev={k:float(win[k]) for k in ["AP50","AP75","sHit50","hit50","fp50","tp50","sAP50"]}
    obj=dict(base=plan(),small=cfg,epochs=dict(P2=src),development=dev,checks=dict(eligible=sum(all(flags(o).values()) for o in options),
        n=len(options),selected=flags(win)))
    print("S",src,mode,setting,dev,flush=True)
    record("S",obj,files+["C0.json"])

def fused():
    base=read(WORK/"ref_dev.json")
    s=read(ROOT/"S.json")
    for key,v in s["development"].items():
        assert abs(v-base[key])<1e-6,(key,v,base[key])
    def flags(r):
        return {k:float(r[k])>=base[k] for k in ("AP50","AP75","tp50","hit50")}|{"fp50":int(r["fp50"])<=base["fp50"],"sHit50":int(r["sHit50"])==base["sHit50"]}
    options=table("dual_dev.csv")
    win=max(options,key=lambda r:(sum(flags(r).values()),float(r["AP50"])))
    d=json.loads(win["config"])
    opts=[r for r in table("mask_dev.csv") if float(json.loads(r["config"])["amount"])>0.]
    m=max(opts,key=lambda r:(int(r['folds_better']),float(r["miou"])))
    c=dict(json.loads(m["config"]),name="fusion",epoch=20)
    dev={k:float(win[k]) for k in ["AP50","AP75","sHit50","hit50","fp50","tp50","sAP50"]}
    dev['mIoU']=float(m["miou"])
    dev['macro_f1']=read(ROOT/'C0_dev.json')['macro_f1']
    s.update(plus=dict(primary="S+",plans={"S+":dict(det=d,seg=c),"S":dict(det=None,seg=dict(name="S"))}),
        development=dev,checks=dict(eligible=sum(all(flags(o).values()) for o in options),n=len(options),selected=flags(win),
        mask_folds=int(m["folds_better"]),masks=len(opts),masks_passing=sum(int(j["folds_better"])==4 for j in opts)))
    s["epochs"].update(roi=d["roi"],edge=d["edge"],pixel=20)
    print('Plus',d,c,dev)
    record("Plus",s,["S.json","dual_dev.csv","mask_dev.csv"])

def detector():
    from guard_dev import det_config
    b=read(WORK/"rbase_dev.json")
    def flags(r):
        return {k:float(r[k])>b[k] for k in ["AP50","AP75","hit50"]}|{k:float(r[k])>=b[k] for k in ["sHit50","tp25","tp50"]}|{k:float(r[k])<=b[k] for k in ["fp25","fp50"]}|{"all_folds":int(r["folds_up"])==4}
    pool=table("guard_dev.csv")
    win=max(pool,key=lambda r:(sum(flags(r).values()),float(r["AP50"])))
    choice=dict(config=det_config(win),epoch=int(win['epoch']),selected=flags(win),
        n=len(pool),passed=sum(all(flags(o).values()) for o in pool),
        dev={k:float(win[k]) for k in ("AP50","AP75","sHit50","hit50","fp25","tp25","fp50","tp50")})
    print(choice,flush=True)
    path=ROOT/"detector.json"
    assert not path.exists()
    write(path,choice)
def final():
    d=read(ROOT/"detector.json")
    opts=[q for q in table("contour_dev.csv") if float(q["weight"])>0 and float(q["vote"])>0]
    seg=max(opts,key=lambda r:(int(r["folds_up"]),float(r["miou"])))
    cfg={"kind":seg["kind"],**{k:float(seg[k]) for k in ("weight","vote","bias")}}
    s=read(ROOT/"Plus.json")
    s.update(r=dict(primary='R',recipes={"R":dict(det=d["config"],mask=cfg),"S+":dict(det=None,mask=None),
        "Det":dict(det=d["config"],mask=None),"Mask":dict(det=None,mask=cfg)}),
        development=dict(d["dev"],mIoU=float(seg["miou"]),macro_f1=read(ROOT/"C0_dev.json")["macro_f1"]),
        checks=dict(eligible=d['passed'],n=d['n'],selected=d["selected"],mask_folds=int(seg["folds_up"]),
                    masks=len(opts),masks_passing=sum(int(j["folds_up"])==4 for j in opts)))
    s["epochs"].update(dense=d["epoch"],focus=20,context=20)
    print("C",s["r"],s["development"])
    record("C",s,["Plus.json","detector.json","guard_dev.csv","contour_dev.csv"])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["small","fused","detector","final"])
    globals()[p.parse_args().stage]()
