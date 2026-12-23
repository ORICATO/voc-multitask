"""Select archived threshold-crossing foreground examples and reproduce their masks."""
from pathlib import Path
import json
import sys
from collections import Counter
import numpy as np
from PIL import Image
from archive import read_maps
from pictures import WORK, DATA, ROOT, VOC

def dense(compact):
    indices, counts = compact
    cm = np.zeros(441,dtype=np.int64)
    cm[indices] = counts
    return cm.reshape(21,21)

def score(cm,c):
    tp=int(cm[c,c])
    gt=int(cm[c,:].sum())
    pred=int(cm[:,c].sum())
    union=gt+pred-tp
    return dict(tp=tp,gt=gt,pred=pred,union=union,iou=tp/union if union else None)

def select():
    rows=[]
    for id_,item in read_maps().items():
        cm=[dense(x["seg"][key]) for x,key in [(item["base"],"identity"),(item["base"],"image_and_box"),(item["best"],"image_and_box")]]
        for c in range(1,21):
            b,j,e=[score(m,c) for m in cm]
            if b["gt"]<1: continue
            delta=e["iou"]-b["iou"]
            cross="up" if b["iou"]<.5<=e["iou"] else ("down" if e["iou"]<.5<=b["iou"] else "same")
            rows.append(dict(id=id_,split=item["split"],cls=VOC[c-1],class_id=c,base=b,joint=j,best=e,delta=delta,edit=e["iou"]-j["iou"],cross=cross,base_line=item["base_line"],best_line=item["best_line"]))
    stats=Counter(r["cross"] for r in rows)
    hold=Counter(r["cross"] for r in rows if r["split"]=="hold")
    (WORK/"seg-scan.json").write_text(json.dumps(dict(rows=rows,counts=stats,hold_counts=hold),ensure_ascii=False))
    for k in ["up","down"]:
        good=[r for r in rows if r["split"]=="hold" and r["cross"]==k and r["base"]["gt"]>=600]
        good.sort(key=lambda r:abs(r["edit"]),reverse=True)
        for r in good[:14]:
            print(r["id"],r["cls"],k,*(round(r[key]["iou"],4) for key in ["base","joint","best"]),r["base"]["gt"])

def replay(ids):
    sys.path.insert(0,str(WORK.parent/"external11"))
    import torch
    import evaluate11 as ev
    from data import VOCMultiTask
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    maps=read_maps()
    with torch.inference_mode():
        model,edited,cfg,protocol=ev.load_models()
        ds=VOCMultiTask(ev.PROJECT / "VOCdataset", ids,False,with_original=True)
        per_id={}
        for start in range(0,len(ids),4):
            group=ids[start:start+4]
            batch=[ds[i] for i in range(start,start+len(group))]
            geos=[s["geometry"] for s in batch]
            feats=model.backbone(torch.stack([s["image"] for s in batch]).cuda().float())
            for state,head in [("base",model.heads),("best",edited)]:
                outputs=head(feats,geos)
                items=head.predict(outputs,geos,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
                for i,(id_,s,item,geo) in enumerate(zip(group,batch,items,geos)):
                    original=s["original_mask"].numpy()
                    assert np.array_equal(np.asarray(Image.open(DATA/"trainval_segmentations"/(id_+".png"))),original)
                    joint=ev.rules.apply_selected(item,outputs["segmentation"][i],geo,protocol["recipe"])
                    modes=[("base",item,"identity"),("joint",joint,"image_and_box")] if state=="base" else [("best",joint,"image_and_box")]
                    for mode,obj,ledger_key in modes:
                        raw=obj["mask"].cpu().numpy().astype(np.uint8)
                        cm=ev.confusion_matrix([raw],[original])
                        expected=dense(maps[id_][state]["seg"][ledger_key])
                        distance=int(np.abs(cm-expected).sum()//2)
                        path=WORK/("mask_"+id_+"_"+mode+".png")
                        Image.fromarray(raw).save(path)
                        per_id.setdefault(id_,{})[mode]=dict(path=str(path),confusion_difference=distance)
            print("completed",group,flush=True)
    rows=json.loads((WORK/"seg-scan.json").read_bytes())
    cases=[{**r,"masks":per_id[r["id"]],"gt_mask":str(DATA/"trainval_segmentations"/(r["id"]+".png"))} for r in rows["rows"] if r["id"] in ids and (r["cross"]!="same" or (r["id"],r["cls"]) in {("2008_008362","chair"),("2009_001644","sofa")})]
    if (WORK/"seg.json").exists():
        previous=json.loads((WORK/"seg.json").read_bytes())["cases"]
        cases.extend(r for r in previous if r["id"] not in ids)
    (WORK/"seg.json").write_text(json.dumps(dict(cases=cases,counts=rows["counts"],hold_counts=rows["hold_counts"],replay=protocol),ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(per_id,indent=2,ensure_ascii=False))
if __name__=="__main__":
    if len(sys.argv)==1:select()
    else:replay(sys.argv[1:])
