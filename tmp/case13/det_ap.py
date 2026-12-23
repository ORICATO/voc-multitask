"""Cloud AP matching without any extra display confidence threshold."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from archive import read_maps
import det
from pictures import VOC

items=read_maps()
global_orders=[{} for j in range(3)]
for m,(which,mode) in enumerate([("base","identity"),("base","box_mask"),("best","box_mask")]):
    for c in range(1,21):
        candidates=[]
        for image,x in items.items():
            r=x[which]
            for i,(s,k) in enumerate(zip(r["det"][mode],r["box_classes"])):
                if k==c:
                    candidates.append((s,image,i))
        candidates.sort(key=lambda a:-a[0])
        for order,(_,image,i) in enumerate(candidates,1):
            global_orders[m][image,i]=order

det.THRESHOLD=0.
out=[]; totals=Counter(); changes=Counter()
for image,x in items.items():
    b,z=x["base"],x["best"]
    groups=[det.object_matches(r,key) for r,key in [(b,"identity"),(b,"box_mask"),(z,"box_mask")]]
    n_by_class=Counter(b["gt_classes"])
    for g,variants in enumerate(zip(*groups)):
        for m,(candidate,name) in enumerate(zip(variants,("baseline","joint","best"))):
            totals[name]+=candidate["hit"]
            ix=candidate["pred_index"]
            candidate["score_rank_all_images_for_class"] = None if ix is None else global_orders[m][image,ix]
            candidate["score_rank_in_image_for_class"] = None if ix is None else 1+sum(
                int((sc>candidate["score"] or (sc==candidate["score"] and h<ix)) and cl==b["gt_classes"][g])
                for h,(cl,sc) in enumerate(zip((b if m<2 else z)["box_classes"],(b if m<2 else z)["det"][("identity" if m==0 else "box_mask")])))
        a,j,f=variants
        if a["hit"]==f["hit"]:
            continue
        direction="improved" if f["hit"] else "regressed"
        changes[x["split"],direction]+=1
        rec=dict(id=image,split=x["split"],cls=VOC[b["gt_classes"][g]-1],gt_index=g,gt_box=b["gt_boxes"][g],
                 n_class_gt=n_by_class[b["gt_classes"][g]],direction=direction,baseline=a,joint=j,best=f,
                 base_line=x["base_line"],best_line=x["best_line"])
        out.append(rec)
        print(image,x['split'],rec['cls'],g,rec["n_class_gt"],direction,[(round(v['score'] or 0,3),round(v['iou'] or 0,3),v["score_rank_all_images_for_class"]) for v in variants])
obj=dict(score_threshold=None,iou_threshold=.5,matching="对云端全部已输出候选框按类/分数降序，分配该图 IoU 最高同类真值框。IoU≥0.5 且框此前未被认领才算TP；重叠重复计FP。",
         gt_total=sum(len(x["base"]["gt_boxes"]) for x in items.values()),matched_gt=totals,
         directions={"_".join(k):v for k,v in changes.items()},changes=out,
         ranks="全局排名为315张图的同类预测按分数排序，一张图内亦记录同类排名。漏检时所示预测是归属该目标的候选中IoU最高的一个；没有其他预测已匹配该目标。")
Path(__file__).with_name("det_ap.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
print(totals,changes)
