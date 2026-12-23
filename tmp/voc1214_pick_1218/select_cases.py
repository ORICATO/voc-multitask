from pathlib import Path
import csv, sys, numpy as np, os, json, collections
from PIL import Image
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "最新模型_VOC_1214"
MODEL = BASE / "模型与对照/VOC_1214"
os.environ["VOC_DATA"] = str(BASE / "复现数据/VOCdataset")
sys.path[:0] = [str(MODEL / x) for x in ("src", "test700", "local/lib")]
from protocol import NAMES, sha, outer, targets, annotation, paths, DATA, read, save
from metrics import pairs, match, ious, confusion
from exports import read_export
from score700 import reference

def read_csv(p):
    with p.open(encoding="utf-8-sig") as f:
        return {r["id"]:r for r in csv.DictReader(f)}

def scan():
    fit, val = outer()
    test = (DATA / "split_test.txt").read_text("utf-8-sig").split()
    assert len(set(fit+val+test))==1258+315+700
    fingerprint=sha(MODEL/"model/VOC_ConvNeXtV2_Base.pth")
    rows=[]
    for sp,ids in (("validation",val),("test700",test)):
        folder=MODEL/sp
        pack=folder/"predictions.zip"
        prob=read_csv(folder/"class_probabilities.csv")
        scored=read_csv(folder/"per_image.csv")
        if sp=="validation":
            log=read(folder/"verified.json")
            assert log["export_sha256"]==sha(pack)
            src=[paths(s)[0] for s in ids]
            data=[annotation(s) for s in ids]
            shapes=[d[0] for d in data]
            gt=[d[1:] for d in data]
            refs=[np.array(Image.open(paths(s)[2])) for s in ids]
            labels=targets(ids)
        else:
            log=read(folder/"manifest.json")
            assert log["package_sha256"]==sha(pack)
            checks=read_csv(folder/"image_checksums.csv")
            src=[DATA/f"test/test_images/{s}.jpg" for s in ids]
            shapes=[(int(checks[s]["height"]),int(checks[s]["width"])) for s in ids]
            labels,gt,refs,_=reference(DATA.parent/"VOC700训练集.zip",ids,shapes)
        assert log["weight"]==fingerprint
        cls,dets,masks=read_export(pack,ids,shapes)
        counts=collections.Counter()
        for i,s in enumerate(ids):
            counts['total']+=1
            y=labels[i]; p=cls[i]; d=dets[i]; b,c=gt[i]; ref=refs[i]; mask=masks[i]
            assert shapes[i] == ref.shape == mask.shape
            prob_i=np.array([float(prob[s][n]) for n in NAMES])
            assert np.array_equal(prob_i>=.62,p)
            if p.sum()<2 or not np.array_equal(y>0,p) or (y==0).any(): continue
            counts['multi_correct']+=1
            vis=d[d[:,5]>=.5]
            hit=match(vis,(b,c),.75)
            if len(vis)!=len(b) or (hit<0).any():continue
            counts['perfect75']+=1
            cm=confusion(mask,ref); iou=ious(cm); miou=float(np.nanmean(iou))
            info=scored[s]
            assert abs(miou-float(info["mIoU"]))<1e-10 and int(info["TP"])==len(vis) and int(info["FP"])==int(info["FN"])==0
            present=np.flatnonzero(p)
            if set(present)!=set(c) or set(present+1)!=set(np.unique(ref))-{0,255} or set(present+1)!=set(np.unique(mask))-{0}:continue
            counts['same_classes']+=1
            detiou = pairs(vis[:,:4],b)[np.arange(len(vis)),hit]
            size = cm.sum(1)[1:][present]/cm.sum()
            fg_iou=iou[1:][present]
            h,w=shapes[i]
            assert Image.open(src[i]).size==(w,h)
            if sp=="test700":assert sha(src[i])==checks[s]["sha256"]
            r=dict(id=s,split=sp,file=str(src[i]),w=w,h=h,k=len(present),n=len(vis),cls=[NAMES[j] for j in present],
                   scores=prob_i[present],minconf=prob_i[present].min(),negmax=prob_i[~p].max(),bb=vis,
                   truth=np.column_stack([b[hit],c[hit]]),boxiou=detiou,boxmin=detiou.min(),boxavg=detiou.mean(),
                   area=size,fg=fg_iou,fgmin=fg_iou.min(),fgavg=fg_iou.mean(),bg=iou[0],miou=miou,
                   valid=int(cm.sum()),wrong=int(cm.sum()-np.trace(cm)),minscore=vis[:,5].min())
            rows.append(r)
        print(sp,counts,flush=True)
    rows.sort(key=lambda r:(r['k'],r['fgmin']*.38+r['fgavg']*.24+r['boxmin']*.16+r['minconf']*.07+min(.12,min(r['area']))*.6+r['minscore']*.06),reverse=True)
    save(HERE/"pool.json",rows)
    print("id          gt classes     cls%  det%   boxIoU%   fgIoU%  fg_area%  miou")
    def pc(arr):return ' '.join('%02d'%round(100*x) for x in arr)
    for r in rows:
        print(r['id'],r['n'], '/'.join(t[:5] for t in r['cls']),pc(r['scores']), '|',pc(r['bb'][:,5]),'|',pc(r['boxiou']),'|',pc(r['fg']),'|',pc(r['area']),round(100*r['miou'],2), 'V' if r['split']=='validation' else 'T')
if __name__=="__main__":scan()
