"""At fixed score=.50, use the original course matcher for published Cloud Studio boxes."""
import json
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from archive import read_maps
from pictures import DATA, ROOT, VOC

sys.path.insert(0,str(ROOT/"基线（不包括权重）/_train"))
from metrics import box_iou, detection_map

THRESHOLD=.5


def object_matches(r,key):
    classes=np.array(r["box_classes"])
    scores=np.array(r["det"][key],float)
    gboxes=np.array(r["gt_boxes"],float).reshape(-1,4)
    gt_cls=np.array(r["gt_classes"])
    pairs=box_iou(r["boxes"],gboxes)
    assigned={}
    eligible={}
    for i in np.argsort(-scores,kind="stable"):
        cls=classes[i]
        candidates=np.flatnonzero(gt_cls==cls)
        if not len(candidates):
            continue
        g=int(candidates[np.argmax(pairs[i,candidates])])
        candidate=dict(box=r["boxes"][i],score=float(scores[i]),iou=float(pairs[i,g]),pred_index=int(i))
        eligible.setdefault(g,[]).append(candidate)
        if scores[i]>=THRESHOLD and pairs[i,g]>=.5 and g not in assigned:
            assigned[g]=candidate
    records=[]
    for g in range(len(gboxes)):
        if g in assigned:
            records.append({**assigned[g],"hit":True})
        elif g in eligible:
            # Borderline misses caused by suppression versus geometry are distinguishable.
            # Prefer best-overlap eligible detection. In absence of these, show the
            # highest scoring overlapping prediction below threshold.
            all_items=eligible[g]
            high=[c for c in all_items if c["score"]>=THRESHOLD]
            if high:
                choice=max(high,key=lambda c:c["iou"])
            else:
                choice=all_items[0]
            records.append({**choice,"hit":False})
        else:
            records.append(dict(box=None,score=None,iou=None,pred_index=None,hit=False))
    return records


def main():
    items=read_maps()
    out=[]
    count=Counter()
    truths=[]
    map_inputs=[[],[],[]]
    above=[0,0,0]
    for ID,it in items.items():
        b,e=it["base"],it["best"]
        assert b["gt_classes"]==e["gt_classes"] and np.array_equal(b["gt_boxes"],e["gt_boxes"])
        xml=ET.parse(DATA/"trainval_annotations"/(ID+".xml")).getroot()
        objs=xml.findall("object")
        boxes=[]
        for obj in objs:
            assert int(obj.findtext("difficult","0"))==0,ID
            xy=[int(obj.findtext("bndbox/"+a)) for a in ("xmin","ymin","xmax","ymax")]
            boxes.append([xy[0]-1,xy[1]-1,xy[2],xy[3]])
        assert [VOC.index(obj.findtext("name"))+1 for obj in objs]==b["gt_classes"],ID
        assert np.allclose(np.array(boxes).reshape(-1,4),np.array(b["gt_boxes"]).reshape(-1,4),atol=0.001),ID
        controls=[(b,"identity"),(b,"box_mask"),(e,"box_mask")]
        base,inter,best=[object_matches(r,key) for r,key in controls]
        truths.append(dict(labels=b["gt_classes"],boxes=b["gt_boxes"]))
        for ix,(store,(r,key)) in enumerate(zip(map_inputs,controls)):
            store.append(dict(labels=r["box_classes"],boxes=r["boxes"],scores=r["det"][key]))
            above[ix]+=sum(score>=THRESHOLD for score in r["det"][key])
        for i,(a,bj,z) in enumerate(zip(base,inter,best)):
            count["total_gt"]+=1
            count["base_hit"]+=a["hit"];count["middle_hit"]+=bj["hit"];count["best_hit"]+=z["hit"]
            if a["hit"]==z["hit"]:
                continue
            direction="improved" if z["hit"] else "regressed"
            count[direction]+=1
            cls=VOC[b["gt_classes"][i]-1]
            out.append(dict(id=ID,split=it["split"],gt_index=i,cls=cls,gt_box=boxes[i],
                            width=int(xml.findtext("size/width")),height=int(xml.findtext("size/height")),
                            n_class_gt=b["gt_classes"].count(b["gt_classes"][i]),direction=direction,
                            baseline=a,joint=bj,best=z,base_line=it["base_line"],best_line=it["best_line"]))
    # Original AP uses a stable descending score sort. Assemble rows in canonical val order.
    # Different input ordering can affect exact AP for tied scores; use archived matrix for overall reference.
    maps=[detection_map(p,truths)[0]*100 for p in map_inputs]
    assert np.allclose(maps,[78.84003953077368,80.01006142433476,80.14642990199626],rtol=0,atol=1e-8)
    fixed_point={}
    for name,n,hit in zip(["baseline","joint","best"],above,["base_hit","middle_hit","best_hit"]):
        tp=count[hit]
        fixed_point[name]=dict(tp=tp,fp=n-tp,fn=count["total_gt"]-tp,predictions=n,precision=tp/n,recall=tp/count["total_gt"])
    obj=dict(score_threshold=THRESHOLD,coordinate="zero-based XYXY, xmax/ymax exclusive; XML xmin−1,ymin−1,xmax,ymax",
             match="按置信度从高到低，对同图同类 IoU 最大真值框按 IoU≥0.5 一对一匹配。只计置信度≥0.50。所有 XML 均检查 difficult。",
             missing_display="漏检时如有分数达线的同类框，显示将此目标作为最佳匹配且IoU最高的一个；否则显示将其作为最佳匹配的同类最高分低分框。无此预测则无框。",
             counts=dict(count),operating_point=fixed_point,changes=out,recomputed_map_check=maps)
    Path(__file__).with_suffix(".json").write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    print("COUNTS",count,maps)
    for r in out:
        print(r["id"],r["split"],r["cls"],r["direction"],r["n_class_gt"],[(round(v["score"] or 0,3),round(v["iou"] or 0,3)) for v in [r["baseline"],r["joint"],r["best"]]])


if __name__=="__main__":
    main()
