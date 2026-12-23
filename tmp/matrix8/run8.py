"""Run the five missing cells of a paired C5 / plant bias / segmentation bias ablation."""
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
PREV = ROOT / "clean_plant3_20261205"
LAST = Path(os.environ.get("MATRIX8_ABLATION6", PREV / "ablation6_20261205_090259_o7cky23d"))
SEG_STUDY = Path(os.environ.get("MATRIX8_SEG_STUDY", PREV / "general7b_20261205_094632_g3u598xg"))
sys.path.insert(0, str(LAST))
import ablation6 as a
ev = a.evaluation

CLS = "heads.classification.classifier.bias"
SEG = "heads.segmentation.classifier.bias"
PREFIX = "backbone.stages.3.blocks.2.mlp."
COUNTS = {PREFIX+"fc1.weight":2048, PREFIX+"fc1.bias":2, PREFIX+"fc2.weight":2048,
          PREFIX+"grn.weight":2, PREFIX+"grn.bias":2, CLS:1}
PATCH_SHA = "41b29fbde0c87bdc08a896d3591c55e6ed9780ead0b13e45cc64bc628379de60"
SEG_LOCK_SHA = "f6c97fb732080ae2e78fea58e7869ac748408006a72f8a53612bbbd661524ff8"
ABLATION_SHA = "4f6290d56c8095b123123bcd4b93e16e3d82107f0bc72968e5f13b9924461cb0"
CASES = {"backbone": ["C5"], "bias": ["plant_bias"], "backbone_seg": ["C5","seg"],
         "bias_seg": ["plant_bias","seg"], "combined": ["C5","plant_bias","seg"]}

def verify_changes(base, plant, patch):
    assert set(base)==set(plant) and len(base)==437
    assert all(base[k].shape==plant[k].shape and base[k].dtype==plant[k].dtype for k in base)
    changed={k:int((v!=plant[k]).sum()) for k,v in base.items() if not torch.equal(v,plant[k])}
    assert changed==COUNTS and SEG not in changed, changed
    bias_index=(plant[CLS]!=base[CLS]).nonzero().flatten().tolist()
    assert bias_index==[15]
    assert set(patch["delta"])=={SEG} and patch["candidate"]=="background_minus100"
    assert patch["base_sha256"]==a.NATIVE_SHA
    update=patch["delta"][SEG]
    assert update.shape==base[SEG].shape==(21,) and update.dtype==base[SEG].dtype==torch.float32
    assert update[0].item()==-1.0 and update.count_nonzero().item()==1
    assert (base[SEG]+update)[0].item()!=base[SEG][0].item()
    return changed

def compose_state(base, plant, patch, factors):
    state=dict(base)
    if "C5" in factors:
        for k in COUNTS:
            if k.startswith(PREFIX): state[k]=plant[k]
    if "plant_bias" in factors: state[CLS]=plant[CLS]
    if "seg" in factors: state[SEG]=base[SEG] + patch["delta"][SEG]
    return state

@torch.inference_mode()
def main():
    ev.OUT=HERE/"output"
    ev.OUT.mkdir(exist_ok=False)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    a.verify_hash(Path(a.__file__),ABLATION_SHA)
    for name,value in a.SOURCE_SHA.items(): a.verify_hash(a.STUDY/name,value)
    a.verify_hash(a.CHECKPOINT["original"],a.NATIVE_SHA)
    a.verify_hash(a.CHECKPOINT["edited"],ev.WEIGHTS_SHA)
    a.verify_hash(SEG_STUDY/"output/selection.json",SEG_LOCK_SHA)
    patch_path=SEG_STUDY/"output/selected_delta.pt"
    a.verify_hash(patch_path,PATCH_SHA)
    a.verify_hash(a.STUDY/"output/selection.json",a.LOCK_SHA)
    a.verify_hash(a.STUDY/"output/summary.json",a.OLD_SUMMARY_SHA)
    a.verify_hash(a.SPLIT_FILE, ev.SPLIT_SHA)
    joint=a.load_json(a.STUDY/"output/selection.json")["selected"]
    old=a.load_json(SEG_STUDY/"output/selection.json")
    assert old["selected"]=="background_minus100" and old["patch_sha256"]==PATCH_SHA
    assert joint=={"cls":"box_and_mask","det":"box_mask","seg":"image_and_box"}
    recipes={"native":{**ev.IDENTITY,"cls":"native"},"plant_assist":ev.IDENTITY,"joint":joint}
    ordered=a.load_json(a.STUDY/"output/summary.json")["official_order"]
    splits={s:a.load_json(a.SPLIT_FILE)[s] for s in ("dev","hold")}
    assert len(ordered)==len(set(ordered))==len(set(splits["dev"]+splits["hold"]))==315
    assert len(splits["dev"])==157 and len(splits["hold"])==158 and set(splits["dev"]+splits["hold"])==set(ordered)
    native=torch.load(a.CHECKPOINT["original"],map_location="cpu",weights_only=True)
    old_plant=torch.load(a.CHECKPOINT["edited"],map_location="cpu",weights_only=True)
    patch=torch.load(patch_path,map_location="cpu",weights_only=True)
    assert native["epoch"]==20 and old_plant["source_epoch"]==21 and old_plant["candidate"]=="c5_local_roi_gain12__budget"
    assert old_plant["source_sha256"]==a.NATIVE_SHA
    base,plant=native["model"],old_plant["model"]
    changed=verify_changes(base,plant,patch)
    cfg=native["args"]
    settings={k:cfg[k] for k in ("canvas","seed","train_ratio","class_threshold","score_threshold","nms_iou")}
    assert settings=={k:old_plant["args"][k] for k in settings} and cfg["class_threshold"]==.5
    assert list(ev.split_ids(ev.DATA,cfg["seed"],cfg["train_ratio"])[1])==ordered
    assert ev.VOC_CLASSES[15]=="pottedplant"
    provenance={"plant_vs_original_changed_elements":changed,"plant_bias_index":15,
                "plant_bias_change":float(plant[CLS][15]-base[CLS][15]),
                "seg_parameter":SEG,"seg_index":0,"seg_delta":-1.0,
                "plant_and_seg_disjoint":True,"state_tensor_count":len(base)}
    proto=dict(started_utc=ev.now(),cases=CASES,recipes=recipes,physical_edits=provenance,
               dev_ids=splits["dev"],hold_ids=splits["hold"],official_order=ordered,classes=list(ev.VOC_CLASSES),
               base_sha256=a.NATIVE_SHA,plant_sha256=ev.WEIGHTS_SHA,patch_sha256=PATCH_SHA,
               joint_sha256=a.LOCK_SHA,seg_selection_sha256=SEG_LOCK_SHA,split_sha256=ev.SPLIT_SHA,
               source_sha256={**a.SOURCE_SHA,"ablation6.py":ABLATION_SHA,"run8.py":ev.sha(Path(__file__))},
               torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),batch=8,precision="FP32",settings=settings)
    ev.save("protocol.json",proto)
    print("MATRIX8_LOCKED",ev.sha(ev.OUT/"protocol.json"),flush=True)
    model=ev.MultiTaskModel(ev.build_backbone(None,pretrained=False),ev.MultiTaskHeads()).cuda().float().eval().requires_grad_(False)
    scores,batches={},{}
    for name,factors in CASES.items():
        state=compose_state(base,plant,patch,factors)
        if name=="combined":
            combined=HERE/"epoch21_C5_plantbias_segmentbias.pth"
            saved={**native,"model":state,"matrix8_edits":provenance,"matrix8_protocol_sha256":ev.sha(ev.OUT/"protocol.json")}
            with combined.open("xb") as f: torch.save(saved,f)
            loaded=torch.load(combined,map_location="cpu",weights_only=True)["model"]
            assert loaded.keys()==state.keys() and all(torch.equal(loaded[k],state[k]) for k in state)
            combined_sha=ev.sha(combined)
            model.load_state_dict(loaded,strict=True)
            del loaded
        else:
            model.load_state_dict(state,strict=True)
        scores[name],b=a.collect_checkpoint(name,model,cfg,splits,ordered,recipes)
        batches.update(b)
        print("WEIGHTS",name,scores[name]["all"]["joint"]["mean"],flush=True)
    artifacts={p.name:ev.sha(p) for p in sorted(ev.OUT.iterdir()) if p.is_file()}
    assert sum(map(len,batches.values()))==200
    ev.save("summary.json",dict(finished_utc=ev.now(),scores=scores,protocol_sha256=artifacts["protocol.json"],
                                artifacts=artifacts,official_order=ordered,forward_batch_sizes=batches,
                                combined_checkpoint=combined.name,combined_sha256=combined_sha))
    print("MATRIX8_DONE", {k:scores[k]["all"]["joint"]["mean"] for k in CASES}, flush=True)

if __name__=="__main__": main()
