"""Evaluate the eight fixed C5 / plant-bias / segmentation-bias states with FCOS scale calibration."""
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
PREV = ROOT / "clean_plant3_20261205"
MATRIX = Path(os.environ.get("SCALE8_MATRIX", PREV / "matrix8_20261205_100649_h76hkgyo"))
EXTERNAL = Path(os.environ.get("SCALE8_EXTERNAL", PREV / "phasea8_20261205_100825_msou4j2m"))
sys.path.insert(0,str(MATRIX))
import run8 as previous

a, ev = previous.a, previous.ev
RUN_SHA = "7b34f3a7eae6661def3e83c604d4f272a3b914239c54b19a1d99941b50344998"
BANK_SHA = "8ea5d0e5e556f9a19a8149c13e5c191c9123eb2bcafd9017c41ae2c0047720db"
PARAM = "heads.detection.scales"
CASES = {"original": [], "backbone": ["C5"], "bias": ["plant_bias"], "seg": ["seg"],
         "plant": ["C5","plant_bias"], "backbone_seg": ["C5","seg"],
         "bias_seg": ["plant_bias","seg"], "combined": ["C5","plant_bias","seg"]}

@torch.inference_mode()
def main():
    ev.OUT=HERE / "output"
    ev.OUT.mkdir(exist_ok=False)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    a.verify_hash(Path(previous.__file__),RUN_SHA)
    a.verify_hash(Path(a.__file__),previous.ABLATION_SHA)
    for name,digest in a.SOURCE_SHA.items():
        a.verify_hash(a.STUDY/name,digest)
    a.verify_hash(a.CHECKPOINT["original"],a.NATIVE_SHA)
    a.verify_hash(a.CHECKPOINT["edited"],ev.WEIGHTS_SHA)
    seg_path=previous.SEG_STUDY/"output/selected_delta.pt"
    a.verify_hash(seg_path,previous.PATCH_SHA)
    a.verify_hash(a.STUDY/"output/selection.json",a.LOCK_SHA)
    a.verify_hash(a.SPLIT_FILE,ev.SPLIT_SHA)
    a.verify_hash(previous.SEG_STUDY/"output/selection.json",previous.SEG_LOCK_SHA)
    bank_path=EXTERNAL/"output/patches.pt"
    a.verify_hash(bank_path,BANK_SHA)
    bank=torch.load(bank_path,map_location="cpu",weights_only=True)
    update=bank["a_single_det_scales"]
    assert set(update)=={PARAM}
    scale=update[PARAM]
    assert scale.shape==(5,) and scale.dtype==torch.float32 and torch.isfinite(scale).all() and scale.count_nonzero()==5
    del bank
    orig=torch.load(a.CHECKPOINT["original"],map_location="cpu",weights_only=True)
    other=torch.load(a.CHECKPOINT["edited"],map_location="cpu",weights_only=True)
    seg=torch.load(seg_path,map_location="cpu",weights_only=True)
    native,plant=orig["model"],other["model"]
    changed=previous.verify_changes(native,plant,seg)
    assert PARAM not in changed and PARAM not in seg["delta"] and torch.equal(native[PARAM],plant[PARAM])
    assert native[PARAM].shape==scale.shape and native[PARAM].dtype==scale.dtype
    edited_scale=native[PARAM]+scale
    assert (edited_scale!=native[PARAM]).all()
    prior=a.load_json(MATRIX/"output/protocol.json")
    assert prior["source_sha256"]["run8.py"]==RUN_SHA
    assert prior["base_sha256"]==a.NATIVE_SHA and prior["plant_sha256"]==ev.WEIGHTS_SHA
    assert prior["patch_sha256"]==previous.PATCH_SHA and prior["joint_sha256"]==a.LOCK_SHA
    recipes=prior["recipes"]
    assert recipes["joint"]==a.load_json(a.STUDY/"output/selection.json")["selected"]
    assert recipes["native"]=={**ev.IDENTITY,"cls":"native"} and recipes["plant_assist"]==ev.IDENTITY
    splits={s:prior[s+"_ids"] for s in ("dev","hold")}
    fixed=a.load_json(a.SPLIT_FILE)
    assert all(fixed[s]==v for s,v in splits.items())
    cfg=orig["args"]
    order=prior["official_order"]
    assert order==list(ev.split_ids(ev.DATA,cfg["seed"],cfg["train_ratio"])[1])
    assert len(set(order))==len(order)==315 and (len(splits["dev"]),len(splits["hold"]))==(157,158)
    assert set(order)==set(splits["dev"]+splits["hold"])
    assert prior["settings"]=={k:cfg[k] for k in prior["settings"]}
    sources={**a.SOURCE_SHA,"ablation6.py":previous.ABLATION_SHA,"run8.py":RUN_SHA,
             "scale8.py":ev.sha(Path(__file__))}
    protocol=dict(started_utc=ev.now(),cases=CASES,recipes=recipes,dev_ids=splits["dev"],hold_ids=splits["hold"],
                  official_order=order,classes=list(ev.VOC_CLASSES),base_sha256=a.NATIVE_SHA,plant_sha256=ev.WEIGHTS_SHA,
                  patch_sha256=previous.PATCH_SHA,joint_sha256=a.LOCK_SHA,split_sha256=ev.SPLIT_SHA,source_sha256=sources,
                  scale_bank_sha256=BANK_SHA,scale_name="a_single_det_scales",scale_parameter=PARAM,
                  scale_delta=scale.tolist(),original_scales=native[PARAM].tolist(),edited_scales=edited_scale.tolist(),
                  all_cells_scale=True,core_physical_edits=changed,matrix_protocol_sha256=ev.sha(MATRIX/"output/protocol.json"),
                  settings=prior["settings"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),batch=8,precision="FP32")
    ev.save("protocol.json",protocol)
    print("SCALE8_LOCKED",ev.sha(ev.OUT/"protocol.json"),flush=True)
    model=ev.MultiTaskModel(ev.build_backbone(None,pretrained=False),ev.MultiTaskHeads()).cuda().float().eval().requires_grad_(False)
    scores,batches={},{}
    for name,factors in CASES.items():
        state=previous.compose_state(native,plant,seg,factors)
        state[PARAM]=edited_scale
        model.load_state_dict(state,strict=True)
        scores[name],b=a.collect_checkpoint(name,model,cfg,splits,order,recipes)
        batches.update(b)
        print("SCALE8_CELL",name,scores[name]["all"]["joint"]["mean"],flush=True)
    artifacts={p.name:ev.sha(p) for p in sorted(ev.OUT.iterdir()) if p.is_file()}
    assert sum(map(len,batches.values()))==320
    ev.save("summary.json",dict(finished_utc=ev.now(),scores=scores,protocol_sha256=artifacts["protocol.json"],
                                artifacts=artifacts,official_order=order,forward_batch_sizes=batches))
    print("SCALE8_DONE", {k:scores[k]["all"]["joint"]["mean"] for k in CASES}, flush=True)

if __name__=="__main__":
    main()
