"""One fixed E27C-S inference per clean training image. Same scoring rules as validate_final.py."""
import argparse,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"源码"))
from settings import ROOT,DATA,digest,read,write,check_splits,ids,image_path,annotation,area512
from detect import DEFAULT,load_detector
from inference import preprocess
from validate_final import class_truth
from cache_study import hashed
from measure import metrics,reference
from val_metrics import save_csv,average_f1,mask_scores,confusion
from voc_kd_inputs.metrics import macro_f1,mean_iou

@torch.inference_mode()
def run(dest):
    check_splits()
    names=ids("train")
    assert len(set(names))==len(names)==1258
    split_sha=digest(ROOT/"train_ids.txt")
    assert split_sha==read(ROOT/"训练记录"/"p2_v2"/"train.json")["train_ids_sha256"]
    checkpoint_sha=digest(DEFAULT)
    valid=read(ROOT/"复核"/"完整权重核验.json")
    assert checkpoint_sha==valid["checkpoint_sha256"]
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load_detector(DEFAULT,device)
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert net.base["size"]==512 and net.config==read(ROOT/"模型参数"/"locked.json")["plans"]["S"]
    seen=[]
    hook=net.student.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    truth=[];cls=[];probs=[];rows=[];masks=[];targets=[];cm=[]
    pred={"C":[],"S":[]}
    dest.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    print("Verified",device,checkpoint_sha,split_sha,flush=True)
    try:
        for i in range(0,len(names),4):
            chunk=names[i:i+4]
            batch=[preprocess(image_path(s),512) for s in chunk]
            improved,base=net(batch,return_base=True)
            for sid,c,s in zip(chunk,base,improved,strict=True):
                g=annotation(sid)
                truth.append(g)
                with Image.open(DATA/"trainval"/"trainval_segmentations"/(sid+".png")) as img:
                    label=np.array(img,dtype=np.uint8)
                assert label.shape==s["mask"].shape==g["shape"] and s["mask"].max()<=20
                for field in ("mask","class_probabilities","class_present"):
                    np.testing.assert_array_equal(c[field],s[field])
                np.testing.assert_array_equal(s["class_present"],s["class_probabilities"]>=net.base["classification"]["thresholds"])
                cls.append(s["class_present"]);probs.append(s["class_probabilities"])
                targets.append(label);masks.append(s["mask"])
                cm.append(confusion(s["mask"],label))
                for code,d in zip(("C","S"),(c,s)):
                    assert len(d["boxes"])==len(d["scores"])==len(d["labels"])<=100
                    assert np.isfinite(d["scores"]).all() and np.isfinite(d["boxes"]).all()
                    assert np.all(d["boxes"][:,2:]>d["boxes"][:,:2])
                    assert np.all((d["scores"]>=0)&(d["scores"]<=1)) and np.all((d["labels"]>=1)&(d["labels"]<=20))
                    pred[code].append(reference(d))
                rows.append(dict(ID=sid,gt=len(g["boxes"]),small=int((area512(g["boxes"],g["shape"])<1024).sum()),
                            C_boxes=len(c["boxes"]),S_boxes=len(s["boxes"]),
                            C_sha256=hashed(c,("boxes","labels","scores")),S_sha256=hashed(s,("boxes","labels","scores")),
                            mask_sha256=hashed(s,("mask",)),classification_and_segmentation_equal=True))
            if i%160==0 or len(rows)==len(names):
                print("train",len(rows),"/1258",round(time.monotonic()-t,1),"s",flush=True)
    finally:
        hook.remove()
    assert seen==[4]*314+[2] and len(rows)==len(names)
    assert sum(r["gt"] for r in rows)==2620 and sum(r["small"] for r in rows)==151
    elapsed=time.monotonic()-t
    truth_cls=class_truth(names)
    assert np.isin(truth_cls,[-1,0,1]).all()
    f1=macro_f1(np.array(cls),truth_cls)
    miou,_=mean_iou(masks,targets)
    np.testing.assert_allclose([f1,miou],[average_f1(np.asarray(cls),truth_cls).mean(),mask_scores(np.sum(cm,axis=0))[0]],atol=1.e-12,rtol=0.)
    del masks,targets
    save_csv(dest/"逐图核验.csv",rows)
    np.savez_compressed(dest/"classification_segmentation.npz",ids=names,classes=cls,confidence=probs,matrices=cm)
    report=dict(checkpoint_sha256=checkpoint_sha,train_ids_sha256=split_sha,split="train",seed=42,unique_images=len(names),
                batch_size=4,backbone_batches=len(seen),images_seen_by_backbone=sum(seen),eval_mode=True,
                augment=False,device=device,precision="fp32",canvas=512,inference_with_io_sec=elapsed,
                identical_classification_and_segmentation=len(rows),scores={})
    print("F1",f1,"mIoU",miou,flush=True)
    for code,ds in pred.items():
        arrays={k:np.concatenate([d[k] for d in ds]) for k in ("boxes","scores","labels")}
        np.savez_compressed(dest/(code+"_1258.npz"),ids=names,counts=[len(d["boxes"]) for d in ds],**arrays)
        stats=metrics(ds,truth,verify=True)
        stats.update(macro_f1=f1,mIoU=miou,mean=(f1+miou+stats["AP50"])/3,export_mean=(f1+miou+stats["integer_AP50"])/3)
        report["scores"][code]=stats
        print(code,stats,flush=True)
    assert checkpoint_sha==digest(DEFAULT)
    write(dest/"训练集成绩.json",report)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=HERE)
    run(p.parse_args().output)
