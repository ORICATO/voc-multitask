"""Independent replay using the exported checkpoint, validation annotations and fixed ID list only."""
import argparse,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from settings import ROOT,DATA,WORK,ids,image_path,annotation,write,read,digest,check_splits,NAMES
from detect import load_detector,DEFAULT
from inference import preprocess
from cache_study import hashed
from measure import metrics,reference
from val_metrics import save_csv
from voc_kd_inputs.metrics import mean_iou,macro_f1

def class_truth(names):
    samples=set(names)
    values=[]
    for category in NAMES:
        with (DATA/"trainval"/"trainval_classification"/(category+"_trainval.txt")).open(encoding="utf-8-sig") as src:
            lbl={k:int(v) for k,v in (line.split() for line in src if line.strip()) if k in samples}
        values.append([lbl[n] for n in names])
    return np.array(values).T

@torch.inference_mode()
def evaluate(path,output,batch_size=4):
    check_splits()
    val=ids("validation")
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=load_detector(path,device)
    observed=[]
    hook=net.student.backbone.register_forward_hook(lambda m,x,y:observed.append(len(x[0])))
    truth=[];masks=[];cls=[];targets=[];records=[]
    results={"C":[],"S":[]}
    accuracy=read(ROOT/"review.json") if (ROOT/"review.json").exists() else None
    t=time.monotonic()
    try:
        for i in range(0,len(val),batch_size):
            names=val[i:i+batch_size]
            batch=[preprocess(image_path(n),512) for n in names]
            upgraded,baseline=net(batch,return_base=True)
            for sid,orig,enh in zip(names,baseline,upgraded,strict=True):
                g=annotation(sid);truth.append(g)
                with Image.open(DATA/"trainval"/"trainval_segmentations"/(sid+".png")) as img:
                    targets.append(np.array(img,dtype=np.uint8))
                for k in ("class_probabilities","class_present","mask"):
                    np.testing.assert_array_equal(orig[k],enh[k])
                assert len(enh["boxes"])<=100 and len(enh["boxes"])==len(enh["labels"])==len(enh["scores"])
                assert np.isfinite(enh["boxes"]).all() and np.isfinite(enh["scores"]).all()
                assert np.all(enh["boxes"][:,2:]>enh["boxes"][:,:2])
                assert np.all((enh["scores"]>=0)&(enh["scores"]<=1))
                cls.append(enh["class_present"]);masks.append(enh["mask"])
                results["C"].append(reference(orig))
                results["S"].append(reference(enh))
                a,b=(hashed(item,("boxes","labels","scores")) for item in (orig,enh))
                records.append(dict(image_id=sid,C_detection=a,S_detection=b,label_scores_and_classification_identical=True,
                                    mask_identical=True,mask=hashed(orig,("mask",)),C_boxes=len(orig["labels"]),S_boxes=len(enh["labels"])))
            if i%80==0 or len(records)==315:print("replay",len(records),"/315",flush=True)
    finally:hook.remove()
    elapsed=time.monotonic()-t
    assert observed==[min(batch_size,len(val)-k) for k in range(0,len(val),batch_size)]
    assert len(records)==len(masks)==len(set(val))==315
    iou,_=mean_iou(masks,targets)
    f1=macro_f1(np.array(cls),class_truth(val))
    report=dict(checkpoint_sha256=digest(path),backbone_passes=sum(observed),batches=len(observed),
                n_validation=315,device=device,elapsed_with_io=elapsed,classification_and_masks_equal=315,
                base_parameters=sum(p.numel() for p in net.student.parameters()),added_parameters=sum(p.numel() for p in net.aux.parameters()),
                scores={})
    output.mkdir(exist_ok=True,parents=True)
    for recipe,ds in results.items():
        stats=metrics(ds,truth,verify=True)
        stats.update(macro_f1=f1,mIoU=iou,mean=(f1+iou+stats["AP50"])/3,export_mean=(f1+iou+stats["integer_AP50"])/3)
        if accuracy and batch_size==4:
            expected=accuracy[recipe]["validation"]
            for k,ref in expected.items():
                assert abs(stats[k]-ref)<1e-8,(k,stats[k],ref)
        report["scores"][recipe]=stats
        print(recipe,stats,flush=True)
        arrays={k:np.concatenate([d[k] for d in ds]) for k in ("boxes","scores","labels")}
        np.savez_compressed(output/(recipe+"_315.npz"),ids=val,counts=[len(d["boxes"]) for d in ds],**arrays)
    save_csv(output/"逐图核验.csv",records)
    write(output/"完整权重核验.json",report)
    print("verified",len(records),"images",round(elapsed,1),"s")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--batch",type=int,choices=(1,4),default=4)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    evaluate(args.full,args.output or ROOT/("复核" if args.batch==4 else "单图复核"),args.batch)
