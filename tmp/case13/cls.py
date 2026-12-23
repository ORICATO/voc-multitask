"""Reconcile every archived VOC class decision with the source class labels."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
DATA = ROOT / "VOCdataset/trainval"
REF = ROOT / "三任务综合优化_单次前向/权重编程消融实验/output"
EDIT = ROOT / "课程原图方法消融实验/含检测尺度的扩展消融/output"
OUT = Path(__file__).with_suffix(".json")

def targets():
    labels = {}
    for cat in VOC:
        src = DATA / "trainval_classification" / (cat + "_trainval.txt")
        for number, line in enumerate(src.read_text(encoding="utf-8-sig").splitlines(), 1):
            name, state = line.split()
            labels[name, cat] = (int(state), number)
    return labels

def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        records = {}
        for lineno, line in enumerate(stream, 1):
            row=json.loads(line)
            assert row["id"] not in records
            records[row["id"]] = (lineno,row)
        return records

def box(r, j):
    boxes = [(i,s) for i,(s,c) in enumerate(zip(r["det"]["identity"],r["box_classes"],strict=True)) if c==j+1]
    if not boxes:
        return dict(score=0.,box=None)
    idx,score=max(boxes,key=lambda x:x[1])
    return dict(score=score,box=r["boxes"][idx])

def evidence(r,j):
    """When the .40 route fires, identify a qualifying box from the rerank multiplier."""
    if r["class_probabilities"][j]>=.5:return "classification>=0.50",None
    threshold=.5 if j==15 else .75
    best=box(r,j)
    if best["score"]>=threshold:return f"max_box>={threshold:.2f}",best
    if j!=15:
        for i,(c,s,v) in enumerate(zip(r["box_classes"],r["det"]["identity"],r["det"]["box_mask"],strict=True)):
            if c!=j+1 or s<.4:continue
            # The score rescales by .65 + .35 sqrt(min(4*u,1)); verify the threshold 5/49.
            if v/s >= .65+.35*(4*5/49)**.5-0.000001:
                return "box>=0.40 and >=5/49 same-class mask samples",dict(score=s,box=r["boxes"][i])
    return "no_positive_evidence",None

def main():
    labels=targets()
    rows,images=[],[]
    tally=Counter()
    conf={k:[[0,0,0] for _ in VOC] for k in "BJE"}
    for split,expect in [("dev",157),("hold",158)]:
        bfile=REF/f"original_{split}.jsonl"
        efile=EDIT/f"seg_{split}.jsonl"
        bs,es=read(bfile),read(efile)
        assert bs.keys()==es.keys() and len(bs)==expect
        for id_, (bl,b) in bs.items():
            el,e=es[id_]
            assert b["class_labels"]==e["class_labels"]
            assert (DATA/"trainval_images"/(id_+".jpg")).is_file()
            errors={k:[] for k in "BJE"}
            rows_idx=len(rows)
            for j,cat in enumerate(VOC):
                state,line=labels[id_,cat]
                assert b["class_labels"][j]==state
                native,joint,best=b["cls"]["native"][j],b["cls"]["box_and_mask"][j],e["cls"]["box_and_mask"][j]
                assert native==(b["class_probabilities"][j]>=.5)
                for k,yes in zip("BJE",(native,joint,best),strict=True):
                    if state==0:continue
                    if yes!=(state==1):errors[k].append(cat)
                    if yes and state==1:conf[k][j][0]+=1
                    elif yes:conf[k][j][1]+=1
                    elif state==1:conf[k][j][2]+=1
                if native==joint==best:continue
                reason,witness=evidence(e,j)
                assert best==(reason!="no_positive_evidence"),(id_,cat,best,reason)
                assert not native
                mark="ignored" if state==0 else "fixed" if state==1 else "regressed"
                if best!=native:tally[split+"_"+mark]+=1
                if best!=joint:tally[split+"_from_joint_"+mark]+=1
                peak=box(e,j)
                rows.append(dict(id=id_,split=split,category=cat,class_id=j+1,truth=state,B=native,J=joint,E=best,
                           base_p=b["class_probabilities"][j],best_p=e["class_probabilities"][j],base_peak=box(b,j),
                           best_peak=peak,reason=reason,witness=witness,gt_line=line,base_line=bl,best_line=el,kind=mark))
            record=dict(id=id_,split=split,base_line=bl,best_line=el,errors=errors,wrong_B=len(errors["B"]),wrong_J=len(errors["J"]),wrong_E=len(errors["E"]))
            images.append(record)
            for row in rows[rows_idx:]:
                for k in "BJE":row["wrong_"+k]=record["wrong_"+k]
    modes={}
    for split in ["dev","hold","all"]:
        ims=[i for i in images if split=="all" or i["split"]==split]
        modes[split]=dict(images=len(ims),**{"exact_"+k:sum(not a["wrong_"+k] for a in ims) for k in "BJE"},
                          wrong_to_right=sum(a["wrong_B"]>0 and a["wrong_E"]==0 for a in ims),
                          right_to_wrong=sum(a["wrong_B"]==0 and a["wrong_E"]>0 for a in ims))
    f1={k:100*sum(2*t/(2*t+f+n) for t,f,n in arr)/len(arr) for k,arr in conf.items()}
    assert abs(f1["B"]-87.61408097)<1e-8 and abs(f1["E"]-92.62928957)<1e-8
    OUT.write_text(json.dumps(dict(rows=rows,images=images,tally=dict(tally),modes=modes,macro_f1=f1),ensure_ascii=False),encoding="utf-8")
    print(tally,modes,f1)
    for r in rows:
        if r["split"]=="hold" and ((r["wrong_B"]==0)!=(r["wrong_E"]==0)):
            print(r["id"],r["category"],r["truth"],round(r["base_p"],4),round(r["best_peak"]["score"],4),r["wrong_B"],r["wrong_E"],r["reason"])
if __name__=="__main__":main()
