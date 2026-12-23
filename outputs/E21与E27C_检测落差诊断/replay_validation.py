"""Trace only the 315 validation images. Restore the exact C detector, without any fitting."""
import argparse, csv, json, runpy, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAL = HERE.parent/"combo3_ep27_512逐类分类阈值校准"
sys.path.insert(0,str(CAL/"源码"))
from inference import preprocess,detect_many
from cache_raw import setup,extract
from candidates import CandidateImage
from validate_thresholds import annotation, digest, load_weights
from fusion import pool_at
from suppression import select_boxes
from evaluation import overlaps,NAMES
from voc_kd_inputs.metrics import detection_map
ev = runpy.run_path(str(HERE.parent/"combo3_ep27_验证集优化"/"源码"/"evaluation.py"))

def overlap(boxes,labels,g):
    vals=overlaps(np.asarray(boxes,float),np.asarray(g["boxes"],float))
    if labels is not None:
        vals[labels[:,None]!=g["labels"][None,:]]=0
    return vals

def get_trace(raw,grid,g,final,recipe):
    y=g["labels"]
    candidates=[level for level in grid.levels]
    uncut=torch.cat([level.boxes[level.valid_boxes] for level in candidates]).cpu().numpy()
    raw_scores=torch.cat([level.scores[level.valid_boxes][:,torch.as_tensor(y-1,device=level.scores.device)] for level in candidates]).cpu().numpy()
    geom=overlap(uncut,None,g)
    qualified=geom*(raw_scores>recipe["threshold"])
    p=pool_at(raw,recipe["threshold"])
    selection=overlap(p["boxes"],p["labels"],g)
    k,_=select_boxes(p["boxes"],p["scores"],p["labels"],recipe["nms"],limit=max(len(p["scores"]),1))
    after=overlap(final["boxes"],final["labels"],g)
    match=ev["match_one_image"](final,g)
    hit=np.isin(np.arange(len(y)),match)
    steps=[geom,qualified,selection,selection[k],selection[k[:100]],after]
    covered=np.stack([m.max(0,initial=0)>=.50 for m in steps],1)
    assert np.all(covered[:,1:5]<=covered[:,:4])
    assert np.all(covered[hit,-1])
    stage=np.select([hit,covered[:,-1],covered[:,4],covered[:,3],covered[:,2],covered[:,1],covered[:,0]],
                    ["命中","匹配竞争","坐标修正后不达标","每图100框上限","同类NMS","候选截断","同类分数不足"],"原始定位不足")
    return stage

@torch.inference_mode()
def run(args):
    setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_weights(args.checkpoint,device).eval()
    ids=(CAL/"validation_ids.txt").read_text(encoding="utf-8-sig").split()
    with (CAL/"逐图一致性核验.csv").open(encoding="utf-8-sig") as file:
        hashes={r["图像ID"]:r["检测SHA256"] for r in csv.DictReader(file)}
    assert len(set(ids))==315 and set(ids)==set(hashes)
    plan=json.loads((CAL/"C.json").read_text(encoding="utf-8"))
    recipe,=plan["detection"]["recipes"]
    targets=[]; predictions=[]; records=[]
    trainval=args.data/"trainval"
    for off in range(0,len(ids),4):
        names=ids[off:off+4]
        x,geo=zip(*(preprocess(trainval/"trainval_images"/f"{i}.jpg",512) for i in names),strict=True)
        outputs=model.heads(model.backbone(torch.stack(x).to(device)),geo)
        raw=[extract(outputs,i,g) for i,g in enumerate(geo)]
        det=detect_many(raw,{"C":plan},{})["C"]
        for i,sid in enumerate(names):
            assert digest(det[i],("boxes","labels","scores"))==hashes[sid],sid
            g,_=annotation(trainval,sid)
            targets.append(g)
            predictions.append(det[i])
            grid=CandidateImage(outputs["detection"],i,geo[i])
            stages=get_trace(raw[i],grid,g,det[i],recipe)
            sz=np.prod(g["boxes"][:,2:]-g["boxes"][:,:2],axis=1)*(512/max(raw[i]["shape"]))**2
            for j,label in enumerate(g["labels"]):
                records.append({"图像ID":sid,"目标序号":j+1,"类别":NAMES[label-1],"图中目标数":len(stages),
                                "512下等效边长":np.sqrt(sz[j]),"小目标":int(sz[j]<1024),"诊断":stages[j]})
        if off%80==0 or off+4>=315:print("verified",len(targets),flush=True)
    ap,_=detection_map(predictions,targets)
    assert abs(ap-.8356277001217984)<1e-10
    assert len(records)==676 and sum(r["诊断"]=="命中" for r in records)==609
    with (HERE/"验证集目标追踪.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    data={"ids":ids}
    for prefix,values in [("det",predictions),("gt",targets)]:
        data[prefix+"_n"]=[len(d["boxes"]) for d in values]
        for k in ("boxes","labels","scores"):
            if k in values[0]:data[prefix+"_"+k]=np.concatenate([d[k] for d in values])
    np.savez_compressed(HERE/"val315.npz",**data)
    from collections import Counter
    print(ap,Counter(r["诊断"] for r in records))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    run(parser.parse_args())
