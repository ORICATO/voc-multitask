"""Shared dataset and evaluation protocol for fixed-baseline ablations."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from settings import ROOT,WORK,DATA,NAMES,ZH,ids,area512,annotation,image_path,read,write
from val_metrics import average_f1,confusion,mask_scores,match_one_image,ap_for_boxes,save_csv
from measure import metrics,reference
DETECT_KEYS=("boxes","labels","scores")

def get(sid,split="development",fields=None):
    with np.load(WORK/split/(sid+".npz"),allow_pickle=False) as src:
        return {k:src[k] for k in (fields if fields is not None else src.files)}
def dset(x):return {k:x[k] for k in DETECT_KEYS}
def target(sid,view):
    g=annotation(sid)
    if view=="jitter":
        g["boxes"][:,::2]=g["shape"][1]-g["boxes"][:,2::-2]
    return g
def foreground(names):
    use=set(names)
    a=[]
    for category in NAMES:
        with (DATA/"trainval"/"trainval_classification"/(category+"_trainval.txt")).open(encoding="utf-8-sig") as src:
            labels={i:int(v) for i,v in (line.split() for line in src if line.strip()) if i in use}
        a.append([labels[n] for n in names])
    return np.array(a).T
def seg_target(sid):
    with Image.open(DATA/"trainval"/"trainval_segmentations"/(sid+".png")) as im:return np.array(im,dtype=np.uint8)
def dsummary(pred,gt,verify=False):
    m=metrics(pred,gt,verify=verify)
    middle=large=middlehit=largehit=0
    m75=l75=0
    for p,g in zip(pred,gt):
        matched=match_one_image(p,g);strict=match_one_image(p,g,.75)
        sizes=area512(g["boxes"],g["shape"])
        mid=(sizes>=1024)&(sizes<96**2)
        big=sizes>=96**2
        middle+=int(mid.sum());large+=int(big.sum())
        middlehit+=int(mid[matched[matched>=0]].sum());largehit+=int(big[matched[matched>=0]].sum())
        m75+=int(mid[strict[strict>=0]].sum());l75+=int(big[strict[strict>=0]].sum())
    m.update(medium=middle,large=large,med50=middlehit,large50=largehit,med75=m75,large75=l75)
    return m

def print_det(key,m):
    print(key,"AP50/75",round(100*m["AP50"],3),round(100*m["AP75"],3),"med50/75",m["med50"],m["med75"],"large50/75",m["large50"],m["large75"],"small",m["sHit50"],"fp",m["fp50"],"tp",m["tp50"],flush=True)

if __name__=="__main__":
    names=ids("development")
    gt=[annotation(n) for n in names]
    rows=[get(n,fields=(*DETECT_KEYS,"mask","class_present","class_probabilities")) for n in names]
    cl=foreground(names)
    pred=np.stack([r["class_present"] for r in rows])
    f1=average_f1(pred,cl)
    conf=sum(confusion(r["mask"],seg_target(sid)) for sid,r in zip(names,rows))
    miou,iou=mask_scores(conf)
    met=dsummary(rows,gt,True)
    print_det("E21-S",met)
    print("F1",f1.mean(),"miou",miou,"mean",(miou+f1.mean()+met["AP50"])/3)
    print("counts",met)
    aps=ap_for_boxes(rows,gt);aps75=ap_for_boxes(rows,gt,.75)
    notes=[]
    for i,c in enumerate(ZH):
        notes.append(dict(category=c,F1=f1[i],AP50=aps[i],AP75=aps75[i],IoU=iou[i+1],
                          FP=int((pred[:,i]&(cl[:,i]==-1)).sum()),FN=int((~pred[:,i]&(cl[:,i]==1)).sum())))
        print(c,*[round(float(x)*100,1) for x in (f1[i],aps[i],aps75[i],iou[i+1])],notes[-1]["FP"],notes[-1]["FN"])
    save_csv(ROOT/"开发集基线.csv",notes)
    write(WORK/"ref_dev.json",dict(**met,f1=f1.mean(),miou=miou,ious=iou))

