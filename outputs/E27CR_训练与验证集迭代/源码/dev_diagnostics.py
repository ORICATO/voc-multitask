"""Descriptive baseline diagnosis. Only reads development examples from trainval."""
from rstudy import *
from collections import Counter

def run():
    ns,ds,gt=dev_set()
    labels=foreground(ns)
    pred=np.stack([d["class_present"] for d in ds])
    f1=average_f1(pred,labels)
    mat=np.load(WORK/"base_cm.npy")
    cm=mat.sum(0)
    mean,iou=mask_scores(cm)
    a50=ap_for_boxes(ds,gt);a75=ap_for_boxes(ds,gt,.75)
    lost=Counter();false=Counter();stats=np.zeros((20,4),int)
    for sid,d,g in zip(ns,ds,gt):
        p=match_one_image(d,g);q=match_one_image(d,g,.75)
        u=overlaps(g["boxes"].astype(float),d["boxes"].astype(float))
        v=u*(g["labels"][:,None]==d["labels"])
        for j,c in enumerate(g["labels"]):
            stats[c-1,0]+=1
            if j in p:stats[c-1,1]+=1
            elif v[j].max(initial=0)>=.5:lost["匹配竞争"]+=1
            elif v[j].max(initial=0)>=.3:lost["同类框IoU在0.30至0.50之间"]+=1
            elif u[j].max(initial=0)>=.5:lost["仅有其他类别达标"]+=1
            else:lost["缺少接近的候选"]+=1
            if j in q:stats[c-1,2]+=1
        for j in np.flatnonzero((p<0)&(d['scores']>=.25)):
            stats[d["labels"][j]-1,3]+=1
            false[("重复" if v[:,j].max()>=.5 else "同类框IoU在0.20至0.50之间" if v[:,j].max()>=.2 else "类别不符" if u[:,j].max()>=.5 else "其他")]+=1
    rows=[]
    for j,c in enumerate(ZH):
        a=j+1
        rows.append({"类别":c,"分类F1":f1[j],"分类漏判":int(((~pred[:,j])&(labels[:,j]==1)).sum()),
            "分类误报":int((pred[:,j]&(labels[:,j]==-1)).sum()),"真值框":stats[j,0],"命中50":stats[j,1],"命中75":stats[j,2],
            "分数至少0.25误报":stats[j,3],"AP50":a50[j],"AP75":a75[j],"分割IoU":iou[a],
            "真值被判背景像素":cm[a,0],"分割召回":cm[a,a]/cm[a].sum(),"分割精确率":cm[a,a]/cm[:,a].sum()})
    save_csv(ROOT/"开发集薄弱项.csv",rows)
    summary=dict(ground=sum(map(lambda x:len(x["labels"]),gt)),misses=lost,false_025=false,
            clas_f1=f1.mean(),AP50=a50.mean(),AP75=a75.mean(),mIoU=mean)
    write(ROOT/"开发集基线.json",summary)
    print(summary)
if __name__=="__main__":run()

