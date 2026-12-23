"""Dev control: add fixed uncropped pixel evidence to the unchanged class decision thresholds."""
import torch,numpy as np
from settings import WORK,ROOT,ids,image_path,plan
from protocol import get,save_csv,average_f1,foreground
from pixel import PixelHead
from study import base_net,preprocess
from voc_kd_inputs.overall_rules import _restored

def pooling(logits):
    probs=logits.softmax(0)[1:].flatten(1)
    n=probs.shape[1]
    result=[]
    ranked=probs.topk(max(1,round(n*.02)),dim=1).values
    for frac in (.0005,.002,.005,.02):
        result.append(ranked[:,:max(1,round(n*frac))].mean(1))
    return torch.stack(result).cpu().numpy()

def reinforce(score,evidence,setting):
    if not setting:return score
    alt=evidence[...,setting["index"],:]
    updated=score*(1.-setting["amount"])+alt*setting["amount"]
    if setting["gate"]=="rescue":updated=np.maximum(score,updated)
    if setting["gate"]=="veto":updated=np.minimum(score,updated)
    return updated

@torch.inference_mode()
def run():
    device=torch.device('cuda')
    names=ids("development");y=foreground(names)
    present=np.stack([get(n,fields=["class_probabilities"])["class_probabilities"] for n in names])
    cut=np.array(plan()["classification"]["thresholds"])
    student=base_net(device)
    model=PixelHead().to(device).eval()
    model.load_state_dict(torch.load(WORK/"pixel"/"pixel_20.pth",map_location=device,weights_only=True))
    items=[]
    for i in range(0,len(names),4):
        batch=[preprocess(image_path(j),512) for j in names[i:i+4]]
        logits=model(student.student.backbone(torch.stack([x[0] for x in batch]).to(device)))[0]
        for j,(_,geo) in enumerate(batch):items.append(pooling(_restored(logits[j],geo)))
    pix=np.stack(items)
    baseline=present>=cut
    rows=[]
    for index in range(4):
        for amount in [.05,.1,.2,.3]:
            for gate in ["both","veto","rescue"]:
                cfg=dict(index=index,amount=amount,gate=gate)
                p=reinforce(present,pix,cfg)>=cut
                changed=(p!=baseline)&(y!=0)
                correct=p==(y==1)
                ds=[(average_f1(p[j],y[j])-average_f1(baseline[j],y[j])).mean() for j in np.array_split(np.arange(len(y)),4)]
                rows.append(dict(**cfg,f1=average_f1(p,y).mean(),improved=int((changed&correct).sum()),
                            worsened=int((changed&~correct).sum()),folds_better=int(sum(v>0 for v in ds)),worst=min(ds)))
    save_csv(ROOT/"tag_pixel_dev.csv",rows)
    for r in sorted(rows,key=lambda a:-a["f1"])[:6]:print(r)
if __name__=="__main__":run()

