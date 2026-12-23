"""Camera-independent class checks, with the original 20 thresholds held fixed."""
from rstudy import *
from settings import plan
import csv
def dense_class(p):
    values=np.zeros(20)
    np.maximum.at(values,p["labels"]-1,p["scores"])
    return values

def relabel(p,aux,box,source="base",mix=0.,gate="both"):
    if not mix or source=="base":return p
    if source=="dense":v=box
    elif source=="signal":v=aux[...,0,:]
    elif source=="pixel":v=aux[...,2,:]
    elif source=="broad":v=aux[...,4,:]
    elif source=="consensus":v=.5*box+.25*aux[...,0,:]+.25*aux[...,2,:]
    elif source=="agreement":v=np.sqrt(box*aux[...,0,:])
    else:raise KeyError(source)
    raw=p*(1-mix)+v*mix
    if gate=="rescue":return np.maximum(p,raw)
    if gate=="filter":return np.minimum(p,raw)
    return raw

def run():
    ns,ds,g=dev_set()
    truth=foreground(ns)
    p=np.stack([d["class_probabilities"] for d in ds])
    cuts=np.array(plan()["classification"]["thresholds"])
    old=p>=cuts
    base=average_f1(old,truth).mean()
    print("S+",base)
    rows=[]
    for e in [8,12,16,20,24]:
        aux=np.stack([bank("ctx"+str(e),n)["aux"] for n in ns])
        box=np.stack([dense_class(bank("dense"+str(e),n)) for n in ns])
        for source in ("dense","signal","pixel","broad","consensus","agreement"):
            for mix in [.10,.20,.30,.40]:
                for gate in ["both","filter","rescue"]:
                    pred=relabel(p,aux,box,source,mix,gate)>=cuts
                    changed=(truth!=0)&(old!=pred)
                    better=changed&(pred==(truth==1))
                    part=[float((average_f1(pred[k],truth[k])-average_f1(old[k],truth[k])).mean()) for k in np.array_split(np.arange(len(ns)),4)]
                    rows.append(dict(epoch=e,source=source,mix=mix,gate=gate,f1=float(average_f1(pred,truth).mean()),
                         better=int(better.sum()),worse=int(changed.sum()-better.sum()),up=sum(v>0 for v in part),worst=min(part)))
    save_csv(ROOT/"label_dev.csv",rows)
    for z in sorted(rows,key=lambda a:-a["f1"])[:8]:print(z)
if __name__=="__main__":run()
