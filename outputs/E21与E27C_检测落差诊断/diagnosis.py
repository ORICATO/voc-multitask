"""Aggregate finished scores. Recompute target-level traces only for the validation split."""
import argparse,csv,json,runpy,zipfile
from collections import Counter
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OLD=BASE/"combo3_ep27_验证集优化"
CAL=BASE/"combo3_ep27_512逐类分类阈值校准"
C=BASE/"combo3_ep27_C512_700最终评分"/"C512"
ev=runpy.run_path(str(OLD/"源码"/"evaluation.py"))
zh=dict(zip(ev["NAMES"],"飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split(),strict=True))

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def rows(path):
    with path.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))
def record(path,items):
    with (HERE/path).open("w",encoding="utf-8-sig",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=items[0].keys());wr.writeheader();wr.writerows(items)
def ids(path):
    return path.read_text(encoding="utf-8-sig").split()
def agg(path):
    return {r['mode']:{k:float(v) for k,v in r.items() if k in ['mAP50','AP75','export_AP50','matched','targets','small_gt','small_hits','dense_gt','dense_hits']} for r in rows(path) if r["group"]=="all" and r["recipe"]=="shared_512"}
def aps(path):
    return {r["class"]:float(r["AP50"]) for r in rows(path) if r["mode"]=="joint" and r["recipe"]=="shared_512" and r["AP50"]}
def stats(g):
    n,h=map(int,(g["targets"],g["matched"]))
    s,sh=map(int,(g["small_gt"],g["small_hits"]))
    d,dh=map(int,(g["dense_gt"],g["dense_hits"]))
    return {"全部":(n,h),"小目标":(s,sh),"其余尺寸":(n-s,h-sh),"每图至少4个目标":(d,dh),"每图1至3个目标":(n-d,h-dh)}
def load_val():
    with np.load(HERE/"val315.npz") as db:
        def make(k):
            split=db[k+'_n'].cumsum()[:-1]
            fields=[name for name in ('boxes','labels','scores') if k+'_'+name in db]
            return [dict(zip(fields,items)) for items in zip(*[np.split(db[k+'_'+name],split) for name in fields])]
        return db['ids'].tolist(),make("det"),make("gt")
def train_stats(folder,training):
    n=s=d=0
    for sid in sorted(training):
        tree=ET.parse(folder/"trainval"/"trainval_annotations"/(sid+".xml"))
        scale=512/max(int(tree.findtext("size/"+f)) for f in ("width","height"))
        objects=tree.findall("object")
        n+=len(objects)
        if len(objects)>=4:d+=len(objects)
        for obj in objects:
            x,y,r,b=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
            s+=int((r-x+1)*(b-y+1)*scale**2<1024)
    return n,s,d

def audit(data):
    v=agg(OLD/"finalist_validation.csv")
    t=agg(OLD/"test_selected.csv")
    e21v=read(BASE/"E21与E27_315验证逐图对照"/"summary.json")["metrics"]["E21"]
    e21t=read(BASE/"E21_原始训练权重_700测试评分"/"E21"/"scores.json")
    c=read(C/"scores.json")
    assert e21t["truth_sha256"]==c["truth_sha256"] and e21t["ids_sha256"]==c["ids_sha256"]
    assert c["identical_files_to_shared512"]["detection"]==700
    assert abs(c["mAP50"]-t["joint"]["mAP50"])<1e-10
    # Compare prediction files only. The supplementary test annotation archive is never opened.
    with zipfile.ZipFile(C/"predictions.zip") as a,zipfile.ZipFile(OLD/"入选结果/shared_512/predictions.zip") as b:
        xml=[k for k in a.namelist() if k.startswith("predictions/detection/")]
        assert len(xml)==700 and all(a.read(k)==b.read(k) for k in xml)
    models=[]
    for name,q,r in [("E21 原生",e21v["native"],e21t["scores"]["native"]),("E21 联合",e21v["joint"],e21t["scores"]["joint"]),
                     ("E27 原生 · NMS 0.50",v["native"],t["native"]),("E27-C 联合",v["joint"],c)]:
        models.append([name,100*q["mAP50"],100*r["mAP50"],100*(q["mAP50"]-r["mAP50"])])
    split,det,gt=load_val()
    trainval=set(ids(data/"split_trainval.txt"));test=set(ids(data/"split_test.txt"))
    training=trainval-set(split)
    assert split==ids(CAL/"validation_ids.txt") and not trainval & test and len(test)==700
    assert len(training)==1258 and len(set(split))==315 and set(split)<=trainval
    train=train_stats(data,training)
    va,tst=stats(v["joint"]),stats(t["joint"])
    mix=[]
    for label,group,(n,s,d) in [("训练",training,train),("验证",split,[va[k][0] for k in ("全部","小目标","每图至少4个目标")]),
                              ("测试",test,[tst[k][0] for k in ("全部","小目标","每图至少4个目标")])]:
        mix.append([label,len(group),n,n/len(group),s,100*s/n,d,100*d/n,dict(sorted(Counter(i[:4] for i in group).items()))])
    strata=[];exposure={}
    for key in va:
        n,h=va[key];m,k=tst[key]
        strata.append([key,n,h,h/n*100,m,k,k/m*100,(h/n-k/m)*100])
    for key,other in [('小目标','其余尺寸'),('每图至少4个目标','每图1至3个目标')]:
        standardized=sum(tst[g][0]*va[g][1]/va[g][0] for g in (key,other))/tst['全部'][0]
        exposure[key]={"只替换该组占比后的召回率":100*standardized,"召回率差值_百分点":strata[0][3]-100*standardized}
    traces=rows(HERE/"验证集目标追踪.csv")
    fn=Counter(x['诊断'] for x in traces if x['诊断']!='命中')
    small_fn=Counter(x['诊断'] for x in traces if x['诊断']!='命中' and x['小目标']=='1')
    dense_fn=Counter(x['诊断'] for x in traces if x['诊断']!='命中' and int(x['图中目标数'])>=4)
    assert len(traces)==va["全部"][0] and len(traces)-sum(fn.values())==va["全部"][1]
    assert sum(small_fn.values())==va['小目标'][0]-va['小目标'][1] and sum(dense_fn.values())==va['每图至少4个目标'][0]-va['每图至少4个目标'][1]
    stages=[[k,n,small_fn[k],dense_fn[k]] for k,n in fn.most_common()]
    cv=aps(OLD/"finalist_per_class.csv")
    ct=aps(OLD/"入选结果/shared_512/per_class.csv")
    counts=Counter(x["类别"] for x in traces)
    assert set(cv)==set(ct)==set(zh)
    assert abs(sum(ct.values())/20-c["mAP50"])<1e-10
    np.testing.assert_allclose(ev["ap_for_boxes"](det,gt),[cv[k] for k in zh],atol=1.e-10,rtol=0.)
    gaps=sorted([{"类别":zh[k],"VOC":k,"验证真值数":counts[k],"验证AP50_百分制":cv[k]*100,"测试AP50_百分制":ct[k]*100,
        "下降_百分点":100*(cv[k]-ct[k]),"对mAP50落差的算术贡献_百分点":5*(cv[k]-ct[k])} for k in zh],key=lambda x:-x["下降_百分点"])
    record("20类AP50对照.csv",gaps)
    assert abs(sum(r["对mAP50落差的算术贡献_百分点"] for r in gaps)-models[-1][-1])<1e-8
    groups=[]
    size=np.array([len(g['labels']) for g in gt])
    for names,subset in [(["每图1至3个目标","每图至少4个目标"],size>=4),(["2008–2009 编号","2010 编号"],np.array([i.startswith("2010") for i in split]))]:
        parts=[]
        for flag in [~subset,subset]:
            d=[x for i,x in enumerate(det) if flag[i]];g=[x for i,x in enumerate(gt) if flag[i]]
            num=np.bincount(np.concatenate([t['labels'] for t in g]),minlength=21)[1:]
            parts.append((len(g),num,ev["ap_for_boxes"](d,g)))
        common=np.logical_and(*(x[1]>0 for x in parts))
        for name,(n,num,a) in zip(names,parts):
            groups.append([name,n,int(common.sum()),float(a[common].mean()*100)])
    removed=[];dup_count=0;high_dup=0
    for p,g in zip(det,gt,strict=True):
        iou=ev["overlaps"](p["boxes"].astype(float),g["boxes"].astype(float))
        eligible=((iou>=.5)&(p['labels'][:,None]==g['labels'][None,:])).any(1)
        dup=eligible & (ev["match_one_image"](p,g)<0)
        dup_count+=int(dup.sum());high_dup+=int((dup&(p["scores"]>=.5)).sum())
        removed.append({k:v[~dup] for k,v in p.items()})
    upper=float(ev['ap_for_boxes'](removed,gt).mean()*100)
    aggs={"models":models,"datasets":mix,"recall":strata,"standardization":exposure,"validation_only":dict(
             misses=stages,groups=groups,duplicate_fp=dup_count,duplicate_fp_ge_05=high_dup,perfect_duplicate_removal_ap=upper),
           "other_metrics":{"AP75":[v["joint"]["AP75"]*100,t["joint"]["AP75"]*100],
                            "exportAP50":[v["joint"]["export_AP50"]*100,c["export_AP50"]*100]}}
    (HERE/"诊断汇总.json").write_text(json.dumps(aggs,ensure_ascii=False,indent=2),encoding="utf8")
    print(aggs)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    audit(p.parse_args().data)
