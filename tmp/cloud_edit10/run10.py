"""Fit two train-only edits of epoch 21, lock patches, evaluate four physical checkpoints."""
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
PREV = ROOT / "clean_plant3_20261205"
ABL = Path(os.environ.get("MATRIX8_ABLATION6", PREV / "ablation6_20261205_090259_o7cky23d"))
sys.path.insert(0,str(ABL))
import ablation6 as a
import det10
import seg10

ev = a.evaluation
SOURCE_SHA = "4f6290d56c8095b123123bcd4b93e16e3d82107f0bc72968e5f13b9924461cb0"
CASES = ("original","seg_only","det_only","combined")
METRICS = ("macro_f1","mAP50","mIoU","mean")


def train_loader(ids, cfg):
    ds = ev.VOCMultiTask(ev.DATA,ids,train=False,canvas=cfg["canvas"],with_original=True)
    return torch.utils.data.DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,collate_fn=ev.collate)


def validate_delta(base, patch, kind):
    allowed = {"seg":{"heads.segmentation.classifier.weight","heads.segmentation.classifier.bias"},
               "det":{"heads.detection.scales"}}
    assert set(patch) <= allowed[kind]
    changed = {}
    for key,value in patch.items():
        old = base[key]
        assert value.device.type == "cpu" and value.dtype==old.dtype and value.shape==old.shape
        assert value.is_floating_point() and torch.isfinite(value).all() and value[1:].count_nonzero()==0
        changed[key] = int(((old+value)!=old).sum())
    return changed


def nonplant(scores):
    assert ev.VOC_CLASSES[15]=="pottedplant"
    result = {}
    for metric,key,plant in [("macro_f1","class_f1",15), ("mAP50","class_ap50",15), ("mIoU","class_iou",16)]:
        values = scores[key]
        assert len(values)==(21 if key=="class_iou" else 20)
        result[metric]=float(np.mean([v for i,v in enumerate(values) if i!=plant and v is not None]))
    result["mean"] = sum(result.values())/3
    return result


def score_csv(data):
    rows = []
    for case,parts in data.items():
        for split,settings in parts.items():
            for mode in ("native","joint"):
                item=settings[mode]
                for group,sc in (("all_classes",item),("without_pottedplant",nonplant(item))):
                    rows.append(dict(case=case,split=split,n=item["n"],mode=mode,classes=group,
                                     **{k:100.*sc[k] for k in METRICS}))
    with (ev.OUT/"scores.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def save_patch(name,patch):
    path=ev.OUT/name
    torch.save(dict(base_sha256=a.NATIVE_SHA,delta=patch),path)
    copy=torch.load(path,map_location="cpu",weights_only=True)
    assert set(copy["delta"])==set(patch) and all(torch.equal(copy["delta"][k],v) for k,v in patch.items())
    return ev.sha(path)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    ev.OUT=HERE/"output"
    ev.OUT.mkdir(exist_ok=False)
    a.verify_hash(Path(a.__file__),SOURCE_SHA)
    for name,digest in a.SOURCE_SHA.items():
        a.verify_hash(a.STUDY/name,digest)
    a.verify_hash(a.CHECKPOINT["original"],a.NATIVE_SHA)
    a.verify_hash(a.STUDY/"output/selection.json",a.LOCK_SHA)
    a.verify_hash(a.SPLIT_FILE,ev.SPLIT_SHA)
    ckpt=torch.load(a.CHECKPOINT["original"],map_location="cpu",weights_only=True)
    assert ckpt["epoch"]==20
    cfg,base=ckpt["args"],ckpt["model"]
    train,official=ev.split_ids(ev.DATA,cfg["seed"],cfg["train_ratio"])
    assert len(set(train))==len(train)==1258 and len(set(official))==len(official)==315 and set(train).isdisjoint(official)
    halves=[ [i for i in train if hashlib.sha256(i.encode()).digest()[0]%2==v] for v in (0,1)]
    assert list(map(len,halves))==[637,621]
    joint=a.load_json(a.STUDY/"output/selection.json")["selected"]
    assert joint=={"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}
    recipes={"native":{**ev.IDENTITY,"cls":"native"},"plant_assist":ev.IDENTITY,"joint":joint}
    settings={k:cfg[k] for k in ("seed","canvas","class_threshold","score_threshold","nms_iou","train_ratio")}
    proto=dict(started_utc=ev.now(),base_sha256=a.NATIVE_SHA,joint_sha256=a.LOCK_SHA,
               split_sha256=ev.SPLIT_SHA,case_order=CASES,settings=settings,recipes=recipes,
               train_A=halves[0],train_B=halves[1],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
               precision="FP32",batch=8,source_sha256={f:ev.sha(HERE/f) for f in ("seg10.py","det10.py","run10.py")},
               provenance_sha256={**a.SOURCE_SHA,"ablation6.py":SOURCE_SHA},
               deployment="Only train-guard winners. Four diagnostic ablations use a nonzero candidate even when its guard rejects it.",
               without_plant_definition="Same images and outputs. Remove the plant class from the mean of F1, AP, or IoU, retaining background IoU and all confusion-matrix cells.")
    ev.save("protocol.json",proto)
    device=torch.device("cuda")
    model=ev.MultiTaskModel(ev.build_backbone(None,pretrained=False),ev.MultiTaskHeads()).to(device).float().eval().requires_grad_(False)
    model.load_state_dict(base,strict=True)
    loaders=[train_loader(ids,cfg) for ids in halves]
    seg,bank=seg10.run(model,*loaders,device,ev.OUT)
    assert seg["fit"]["ids"]==halves[0] and seg["b_ids"]==halves[1]
    model.load_state_dict(base,strict=True)
    det=det10.run(model,*loaders,cfg,ev.OUT)
    assert a.load_json(ev.OUT/"det10_A_lock.json")["ids"]==halves[0] and det["report"]["train_B_ids"]==halves[1]
    seg_patch=bank[seg["diagnostic"]]
    det_patch=det["diagnostic_delta"]
    counts={"seg":validate_delta(base,seg_patch,"seg"),"det":validate_delta(base,det_patch,"det")}
    assert all(sum(count.values())>0 for count in counts.values())
    accepted_seg=bank[seg["selected"]]
    accepted_det=det["accepted_delta"]
    assert bool(accepted_seg)==seg["accepted"] and bool(accepted_det)==det["report"]["accepted"]
    assert not accepted_seg or seg["selected"]==seg["diagnostic"]
    assert not accepted_det or all(torch.equal(accepted_det[k],v) for k,v in det_patch.items())
    keep=("combined" if accepted_seg and accepted_det else "seg_only" if accepted_seg else "det_only" if accepted_det else "original")
    full={**seg_patch,**det_patch}
    patchsha=save_patch("diagnostic_delta.pt",full)
    acceptedsha=save_patch("accepted_delta.pt",{**accepted_seg,**accepted_det})
    lock=dict(locked_utc=ev.now(),protocol_sha256=ev.sha(ev.OUT/"protocol.json"),base_sha256=a.NATIVE_SHA,
              adopted_case=keep,seg_diagnostic=seg["diagnostic"],seg_adopted=seg["selected"],
              det_diagnostic_percent=det["report"]["diagnostic_percent"],det_adopted_percent=det["report"]["adopted_percent"],
              changed_elements=counts,diagnostic_delta_sha256=patchsha,accepted_delta_sha256=acceptedsha,
              train_result_sha256={f:ev.sha(ev.OUT/f) for f in ("seg_selection.json","det10.json","det10_A_lock.json")})
    ev.save("selection.json",lock)
    lockhash=ev.sha(ev.OUT/"selection.json")
    print("EDIT10_LOCK",keep,lockhash,flush=True)
    reloaded=torch.load(ev.OUT/"diagnostic_delta.pt",map_location="cpu",weights_only=True)["delta"]
    splits={s:a.load_json(a.SPLIT_FILE)[s] for s in ("dev","hold")}
    assert list(map(len,splits.values()))==[157,158] and set(official)==set(splits["dev"]+splits["hold"])
    scores,batches={},{}
    for case,keys in zip(CASES,[(),seg_patch,det_patch,full]):
        state=dict(base)
        for k in keys:
            state[k]=base[k]+reloaded[k]
        if case==keep and keep!="original":
            path=HERE/"epoch21_train_guard_accepted.pth"
            torch.save({**ckpt,"model":state,"edit10_selection_sha256":lockhash},path)
            saved=torch.load(path,map_location="cpu",weights_only=True)["model"]
            assert all(torch.equal(v,saved[k]) for k,v in state.items())
            del saved
        model.load_state_dict(state,strict=True)
        scores[case],b=a.collect_checkpoint(case,model,cfg,splits,official,recipes)
        batches.update(b)
        print("EDIT10_CASE",case,scores[case]["all"]["native"]["mean"],scores[case]["all"]["joint"]["mean"],flush=True)
    assert sum(map(len,batches.values()))==160 and ev.sha(ev.OUT/"selection.json")==lockhash
    score_csv(scores)
    drift={k:scores["original"]["all"]["native"][k]-v for k,v in a.HISTORICAL_NATIVE.items()}
    assert max(map(abs,drift.values()))<1e-4,drift
    files={p.name:ev.sha(p) for p in sorted(ev.OUT.iterdir()) if p.is_file()}
    ev.save("summary.json",dict(completed_utc=ev.now(),selection_sha256=lockhash,adopted_case=keep,
            scores=scores,forward_batch_sizes=batches,official_order=official,original_minus_historical=drift,
            artifacts=files,accepted_checkpoint=(str(a.CHECKPOINT["original"]) if keep=="original" else str(HERE/"epoch21_train_guard_accepted.pth"))))
    print("EDIT10_DONE",keep,flush=True)


if __name__=="__main__":
    main()
