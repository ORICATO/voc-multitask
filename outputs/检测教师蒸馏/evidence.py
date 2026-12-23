"""FCOS teacher evidence, matched-instance teacher selection, and paired joint evaluation."""
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import torch


def _iou(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4)
    b=np.asarray(b,dtype=float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    area=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]
    return inter/np.maximum(area-inter,1.e-9)


def match_instances(pred,gt):
    """Same greedy, one-to-one matcher as the course AP, restricted to score >= .5."""
    iou=_iou(pred["boxes"],gt["boxes"])
    labels=np.asarray(gt["labels"])
    matches={}
    scores=np.asarray(pred["scores"])
    for i in np.argsort(-scores,kind="stable"):
        if scores[i]<.5:
            break
        indices=np.flatnonzero(labels==pred["labels"][i])
        if len(indices):
            j=int(indices[np.argmax(iou[i,indices])])
            if iou[i,j]>=.5 and j not in matches:
                matches[j]=int(i)
    return matches


def _decode(head,outs,geos,score_threshold,nms_iou,verify):
    """Run native FCOS decoding while carrying each retained box's source level and point index."""
    from voc_heads.assignment import make_points,valid_points
    from voc_heads.detection import _classwise_nms
    shapes=[v.class_logits.shape[-2:] for v in outs]
    points,_=make_points(shapes,outs[0].class_logits.device)
    grids=points.split([h*w for h,w in shapes])
    levels=[]
    for grid,out in zip(grids,outs):
        logits=out.class_logits.flatten(2).transpose(1,2).float()
        center=out.centerness_logits.flatten(2).transpose(1,2).float()
        scores=(logits.sigmoid()*center.sigmoid()).sqrt()
        offsets=out.distances.flatten(2).transpose(1,2).float()
        levels.append((grid,logits,center,scores,offsets))
    native=head.predict(outs,geos,score_threshold,nms_iou) if verify else None
    result=[]
    for b,g in enumerate(geos):
        boxes,conf,labels,level_ids,cell_ids=[],[],[],[],[]
        for k,(grid,logs,center,scores,offsets) in enumerate(levels):
            loc,c=torch.where((scores[b]>score_threshold)&valid_points(grid,g)[:,None])
            s=scores[b,loc,c]
            if s.numel()>1000:
                s,top=s.topk(1000)
                loc,c=loc[top],c[top]
            xy=grid[loc]
            reg=offsets[b,loc]
            boxes.append(torch.cat((xy-reg[:,:2],xy+reg[:,2:]),1))
            conf.append(s);labels.append(c+1)
            level_ids.append(torch.full_like(loc,k));cell_ids.append(loc)
        bx=g.boxes_to_original(torch.cat(boxes))
        sc,lb,lv,cell=map(torch.cat,(conf,labels,level_ids,cell_ids))
        valid=(bx[:,2:]>bx[:,:2]).all(1)&bx.isfinite().all(1)
        bx,sc,lb,lv,cell=(v[valid] for v in (bx,sc,lb,lv,cell))
        keep=_classwise_nms(bx,sc,lb,nms_iou,100)
        bx,sc,lb,lv,cell=(v[keep] for v in (bx,sc,lb,lv,cell))
        if native is not None:
            for name,t in (("boxes",bx),("scores",sc),("labels",lb)):
                if not torch.equal(t,native[b][name]):
                    raise ValueError(f"Native FCOS and provenance decoder disagree on {name}")
        # Keep the scored operating point after native candidate truncation and NMS.
        use=sc>=.5
        bx,sc,lb,lv,cell=(v[use] for v in (bx,sc,lb,lv,cell))
        vectors=sc.new_empty((len(sc),20))
        centers=sc.new_empty(len(sc))
        for k,(_,logs,ctr,_,_) in enumerate(levels):
            idx=lv==k
            vectors[idx]=logs[b,cell[idx]]
            centers[idx]=ctr[b,cell[idx],0]
        if len(sc):
            reproduced=(vectors.gather(1,(lb-1)[:,None]).squeeze(1).sigmoid()*centers.sigmoid()).sqrt()
            torch.testing.assert_close(sc,reproduced,rtol=2e-6,atol=2e-7)
        result.append({k:t.cpu().tolist() for k,t in (("boxes",bx),("scores",sc),("labels",lb),
                      ("logits",vectors),("centerness_logits",centers),("level",lv),("point_index",cell))})
    return result


def _points512(sample,boundaries):
    from voc_heads.assignment import STRIDES,make_points,valid_points,assign_points
    from voc_heads.geometry import ImageGeometry
    geo=ImageGeometry.letterbox(sample["original_size"],(512,512))
    # XML coordinates are integer 1-based inclusive, while original_boxes are continuous XYXY.
    b=sample["original_boxes"].cpu().round()+torch.tensor([1,1,0,0])
    boxes=geo.voc_boxes_to_canvas(b)
    pts,st=make_points([(512//s,512//s) for s in STRIDES],"cpu")
    assigned,_=assign_points(pts,st,valid_points(pts,geo),boxes,sample["original_labels"].cpu(),boundaries=boundaries)
    return torch.bincount(assigned[assigned>=0],minlength=len(b)).tolist()


def _instance_row(sample,views,boundaries):
    gt={"boxes":sample["original_boxes"].cpu().tolist(),"labels":sample["original_labels"].cpu().tolist()}
    h,w=sample["original_size"]
    assignments={v:match_instances(p,gt) for v,p in views.items()}
    counts=_points512(sample,boundaries)
    instances=[]
    for j,(box,label) in enumerate(zip(gt["boxes"],gt["labels"])):
        m={k:v.get(j) for k,v in assignments.items()}
        k,mf=m["original"],m["flip"]
        align=float(_iou([views["original"]["boxes"][k]],[views["flip"]["boxes"][mf]])[0,0]) if k is not None and mf is not None else None
        frac=(box[2]-box[0])*(box[3]-box[1])/(h*w)
        instances.append({"gt_index":j,"label":label,"box":box,"tiny":frac<.01,"area_fraction":frac,
                          "matches":m,"view_iou":align,"eligible":any(v is not None for v in m.values()),
                          "eligible_by_view":{v:idx is not None for v,idx in m.items()},
                          "consistent_both_views":align is not None and align>=.5,
                          "points_512":int(counts[j])})
    return {"id":sample["image_id"],"size":[h,w],"gt":gt,"views":views,"instances":instances}


def _ordered(ds,ids):
    ids=list(ids)
    lookup={i:j for j,i in enumerate(ds.ids)}
    if len(set(ids))!=len(ids) or not set(ids)<=lookup.keys() or ds.train:
        raise ValueError("Need unique, present IDs and deterministic unaugmented dataset")
    return ids,[lookup[i] for i in ids]


def _save_rows(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".partial")
    opener=gzip.open if p.suffix==".gz" else open
    with opener(tmp,"wt",encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(p)


@torch.inference_mode()
def cache_teacher(teacher,ds,ids,path=None,batch_size=4,score_threshold=.05,nms_iou=.6,student_boundaries=None):
    """Return id -> two-view evidence. ds is VOCMultiTask(..., False, canvas=640, with_original=True)."""
    from voc_heads.assignment import DEFAULT_BOUNDARIES
    if teacher.training or ds.canvas!=640:
        raise ValueError("Teacher must be in eval mode and teacher inputs must be 640")
    ids,lookup=_ordered(ds,ids)
    weight=next(teacher.parameters())
    cache={}
    for start in range(0,len(ids),batch_size):
        batch=[ds[j] for j in lookup[start:start+batch_size]]
        normal=[s["geometry"] for s in batch]
        if any(g.flipped for g in normal):
            raise ValueError("Expected unflipped original samples")
        x=torch.stack([s["image"] for s in batch]).to(weight)
        flipped=x.clone()
        for i,g in enumerate(normal):
            l,t=g.pad_xy;h,w=g.resized_size
            flipped[i,:,t:t+h,l:l+w]=x[i,:,t:t+h,l:l+w].flip(-1)
        views={}
        for name,xx,gg in (("original",x,normal),("flip",flipped,[replace(g,flipped=True) for g in normal])):
            views[name]=_decode(teacher.detection,teacher(xx),gg,score_threshold,nms_iou,start==0)
        for k,s in enumerate(batch):
            cache[s["image_id"]]=_instance_row(s,{n:v[k] for n,v in views.items()},student_boundaries or DEFAULT_BOUNDARIES)
    if list(cache)!=ids:
        raise ValueError("Teacher evidence order mismatch")
    if path:
        _save_rows(path,cache.values())
    return cache


def teacher_gate(cache,a0_rows,ids):
    """Dev-only original-view comparison; detection availability and native point assignment stay distinct."""
    ids=list(ids)
    if len(set(ids))!=len(ids):
        raise ValueError("Duplicate gate IDs")
    rows={r["id"]:r for r in a0_rows} if not isinstance(a0_rows,dict) else a0_rows
    gained,lost=[],[]
    total=hits0=hits_t=0
    for i in ids:
        r,a=cache[i],rows[i]
        if r["gt"]["labels"]!=a["gt"]["labels"] or not np.allclose(r["gt"]["boxes"],a["gt"]["boxes"],atol=.01,rtol=0):
            raise ValueError(f"GT mismatch across the two input sizes for {i}")
        hits=match_instances(a["pred"],a["gt"])
        for obj in r["instances"]:
            if not obj["tiny"]:
                continue
            total+=1
            j=obj["gt_index"]; t=obj["matches"]["original"] is not None; old=j in hits
            hits0+=old;hits_t+=t
            if old!=t:
                (gained if t else lost).append({"id":i,"gt_index":j,"label":obj["label"],
                       "points_512":obj["points_512"],"consistent_both_views":obj["consistent_both_views"]})
    assigned=sum(g["points_512"]>0 for g in gained)
    return {"passed":len(gained)>=2 and len(gained)>len(lost) and assigned>=1,
            "images":len(ids),"tiny_total":total,"a0_hits":hits0,"teacher_hits":hits_t,
            "gain_count":len(gained),"loss_count":len(lost),"gained_with_points_512":assigned,
            "gained":gained,"lost":lost,"view":"original","score_min":.5,"iou_min":.5}


@torch.inference_mode()
def evaluate_joint(model,ds,cfg,ids,ledger=None,batch_size=6):
    """Evaluate native student weights with the unchanged course joint recipe at 512."""
    import run_wsp as w
    if model.training or ds.canvas!=512:
        raise ValueError("Use eval-mode student and 512 input")
    ids,lookup=_ordered(ds,ids)
    weight=next(model.parameters())
    rows=[]
    for start in range(0,len(ids),batch_size):
        batch=[ds[j] for j in lookup[start:start+batch_size]]
        geo=[s["geometry"] for s in batch]
        images=torch.stack([s["image"] for s in batch]).to(weight)
        outs=model(images,geo)
        raw=model.heads.predict(outs,geo,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
        for k,(s,g,pred) in enumerate(zip(batch,geo,raw)):
            obj=w.apply_selected(pred,outs["segmentation"][k],g,w.RULE)
            rows.append(dict(w.row_record(s,obj),size=list(s["original_size"])))
    if [r["id"] for r in rows]!=ids:
        raise ValueError("Joint result order mismatch")
    if ledger:
        _save_rows(ledger,rows)
    return rows,w.summarize(rows)


def final_comparison(records):
    """Compute full metrics and actual instance gains/losses (not net changes by image)."""
    import run_wsp as w
    models=sorted(records,key=lambda s:({"A0":0,"A1":1,"A2":2}.get(s,3),s))
    if "A0" not in records:
        raise ValueError("Missing A0 baseline")
    base=records["A0"];ids=[r["id"] for r in base]
    if len(ids)!=315 or len(set(ids))!=315:
        raise ValueError("Expected the 315 distinct final validation images")
    scores={}
    match={}
    for name in models:
        rows=records[name]
        if [r["id"] for r in rows]!=ids:
            raise ValueError("Different final validation IDs")
        match[name]=[]
        for a,b in zip(base,rows):
            if a["gt"]!=b["gt"] or a["y"]!=b["y"]:
                raise ValueError(f"Different evaluation targets for {a['id']}")
            match[name].append(match_instances(b["pred"],b["gt"]))
        scores[name]=w.summarize(rows)
    paired={}
    for l,name in enumerate(models):
        for other in models[:l]:
            changes={k:{"gained":[],"lost":[],"hits_before":0,"hits_after":0,"total":0} for k in ("all","tiny","crowded")}
            for i,r in enumerate(base):
                boxes=np.asarray(r["gt"]["boxes"]).reshape(-1,4); size=int(np.prod(r["size"]))
                wh=(boxes[:,2:]-boxes[:,:2]).prod(1)
                xy=np.maximum(0,np.minimum(boxes[:,None,2:],boxes[None,:,2:])-np.maximum(boxes[:,None,:2],boxes[None,:,:2])).prod(2)
                np.fill_diagonal(xy,0.)
                for j,area in enumerate(wh):
                    now=j in match[name][i];prev=j in match[other][i]
                    for subset,selected in (("all",True),("tiny",area/size<.01),("crowded",np.max(xy[j])/max(1.,area)>=.5)):
                        if not selected:
                            continue
                        group=changes[subset];group["total"]+=1
                        group["hits_before"]+=prev;group["hits_after"]+=now
                        if now!=prev:
                            group["gained" if now else "lost"].append([r["id"],j,r["gt"]["labels"][j]])
            for group in changes.values():
                group.update(gain_count=len(group["gained"]),loss_count=len(group["lost"]))
            for subset,field in (("tiny","tiny_detect"),("crowded","crowd_detect")):
                a,b=(scores[v]["targets"][field] for v in (other,name))
                op=changes[subset]
                if list(a)!=[op["hits_before"],op["total"]] or list(b)!=[op["hits_after"],op["total"]]:
                    raise ValueError(f"{subset} paired identity counts do not match course summary")
            paired[f"{name}_vs_{other}"]={"instances":changes,"metric_change_pp":{
                k:scores[name][k]-scores[other][k] for k in ("macro_f1","map50","miou","mean")}}
    return {"n":len(ids),"metrics":scores,"paired":paired}


def write_final_report(comparison,path):
    """Write a compact Chinese report from measured results; leave checkpoint interpretation to the caller."""
    m=comparison["metrics"]
    lines=["# 检测教师蒸馏的配对验证","",
           f"所有模型使用相同的 {comparison['n']} 张课程验证原图、512 输入和联合推理规则。综合分为分类、检测和分割三项百分制得分的等权平均。","",
           "| 版本 | 分类 Macro-F1 | 检测 mAP50 | 分割 mIoU | 综合 | 极小框命中 | 重叠框命中 |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model,r in m.items():
        t=r["targets"]
        counts=["/".join(map(str,t[x])) for x in ("tiny_detect","crowd_detect")]
        lines.append("| "+" | ".join([model,*[f"{r[k]:.4f}" for k in ("macro_f1","map50","miou","mean")],*counts])+" |")
    lines.extend(["","极小框面积小于原图的 1%；重叠框至少半数面积与另一真值框相交。置信度至少 0.50、同类 IoU 至少 0.50 时，按置信度顺序一对一匹配。按同一图像、同一真值框索引计数。","",
                  "| 配对差值（后者为对照） | 综合变化 | 检测变化 | 全部框找回／丢失 | 极小框找回／丢失 | 重叠框找回／丢失 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for tag,r in comparison["paired"].items():
        d=r["metric_change_pp"]
        counts=[f"{r['instances'][x]['gain_count']}／{r['instances'][x]['loss_count']}" for x in ("all","tiny","crowded")]
        lines.append("| "+" | ".join([tag,f"{d['mean']:+.4f}",f"{d['map50']:+.4f}",*counts])+" |")
    Path(path).write_text("\n".join(lines)+"\n",encoding="utf-8")
