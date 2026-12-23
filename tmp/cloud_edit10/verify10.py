"""Verify the compact Cloud Studio run archive against the official baseline and train guards."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x,y):
    if not math.isclose(x,y,rel_tol=0,abs_tol=1e-10):
        raise ValueError(f"{x} not close to {y}")


def main(path, reference):
    out=path/"output"
    proto=load(out/"protocol.json")
    lock=load(out/"selection.json")
    run=load(out/"summary.json")
    assert sha(out/"protocol.json")==lock["protocol_sha256"]
    assert sha(out/"selection.json")==run["selection_sha256"]
    assert proto["base_sha256"]==lock["base_sha256"]=="0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
    for key in ("run10.py","seg10.py","det10.py"):
        assert sha(path/key)==proto["source_sha256"][key],key
    skipped=[]
    for name,digest in run["artifacts"].items():
        file=out/name
        if not file.exists() and name.endswith(".jsonl"):
            skipped.append(name)
            continue
        assert sha(file)==digest,name
    assert sha(out/"diagnostic_delta.pt")==lock["diagnostic_delta_sha256"]
    assert sha(out/"accepted_delta.pt")==lock["accepted_delta_sha256"]
    score=run["scores"]
    ids_a,ids_b=proto["train_A"],proto["train_B"]
    val=run["official_order"]
    assert [len(set(v)) for v in (ids_a,ids_b,val)]==[637,621,315]
    assert len(set(ids_a+ids_b+val))==1573
    assert all(hashlib.sha256(i.encode()).digest()[0]%2==s for s,g in enumerate((ids_a,ids_b)) for i in g)
    enroll=set(("original","seg_only","det_only","combined"))
    assert set(score)==enroll
    seg=load(out/"seg_selection.json")
    det=load(out/"det10.json")
    da=load(out/"det10_A_lock.json")
    assert seg["fit"]["ids"]==da["ids"]==ids_a and seg["b_ids"]==det["train_B_ids"]==ids_b
    bg=seg["scores"]["identity"]["all"]
    valid={name for name,allm in seg["scores"].items() if allm["all"]["miou"]>bg["miou"]
           and allm["all"]["small_class_macro_bg"]<bg["small_class_macro_bg"]
           and allm["all"]["bg_to_fg"]<=bg["bg_to_fg"]}
    assert valid==set(seg["passing"])
    assert seg["selected"] in (valid or {"identity"}) and seg["diagnostic"]==lock["seg_diagnostic"]!="identity"
    for key in ("scores_A","scores_B"):
        base=det[key]["0"]["all"]
        for r in det[key].values():
            sz=r["all"]["sizes"]
            ok=sz["small"]["net"]>0 and sz["medium"]["net"]>=0 and sz["large"]["net"]>=0 and r["all"]["mAP50"]>=base["mAP50"]-1e-12
            assert ok==r["guard"]
    chosen=str(da["candidate_percent"])
    assert det["accepted"]==(det["scores_A"][chosen]["guard"] and det["scores_B"][chosen]["guard"])
    assert run["adopted_case"]==lock["adopted_case"]
    expected=("combined" if seg["accepted"] and det["accepted"] else "seg_only" if seg["accepted"] else "det_only" if det["accepted"] else "original")
    assert expected==run["adopted_case"]
    with (out/"scores.csv").open(encoding="utf-8-sig",newline="") as src:
        rows=list(csv.DictReader(src))
    assert len(rows)==len({(r["case"],r["split"],r["mode"],r["classes"]) for r in rows})==48
    for row in rows:
        case,split,mode=row["case"],row["split"],row["mode"]
        item=score[case][split][mode]
        assert item["n"]==int(row["n"])=={"dev":157,"hold":158,"all":315}[split]
        av=[]
        for k,key in (("macro_f1","class_f1"),("mAP50","class_ap50"),("mIoU","class_iou")):
            array=item[key];exclude=16 if key=="class_iou" else 15
            x=[v for i,v in enumerate(array) if v is not None and (i!=exclude or row["classes"]=="all_classes")]
            mean=sum(x)/len(x)
            if row["classes"]=="all_classes":
                close(mean,item[k])
            close(mean*100,float(row[k]))
            av.append(mean)
        close(float(row["mean"]),sum(av)/3*100)
        if mode=="native":
            close(item["macro_f1"],score["original"][split][mode]["macro_f1"])
            eq="seg_only" if case=="combined" else "original" if case=="det_only" else case
            close(item["mIoU"],score[eq][split][mode]["mIoU"])
            eq="det_only" if case=="combined" else "original" if case=="seg_only" else case
            close(item["mAP50"],score[eq][split][mode]["mAP50"])
    batches=run["forward_batch_sizes"]
    assert len(batches)==8 and sum(len(batch) for batch in batches.values())==160
    for name,b in batches.items():
        assert sum(b)==(158 if name.endswith("_hold") else 157)
    if reference:
        for row in csv.DictReader(reference.open(encoding="utf-8-sig")):
            if row["weight"]=="original" and row["det_scale"]=="0" and row["inference"] in ("0000","1111"):
                base=score["original"][row["split"]]["native" if row["inference"]=="0000" else "joint"]
                for k in ("macro_f1","mAP50","mIoU","mean"):
                    close(float(row[k+"_100"]),100*base[k])
    return dict(passed=True,score_csv_rows=len(rows),n_fresh_validation_batches=160,adopted_case=expected,
                verified_raw_ledgers_absent_locally=not skipped,cloud_only_hashed_ledgers=skipped,
                protocol_sha256=lock["protocol_sha256"],selection_sha256=run["selection_sha256"],
                historical_reference_compared=bool(reference))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--save",type=Path)
    args=parser.parse_args()
    result=main(args.run_directory,args.reference)
    if args.save:
        args.save.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
