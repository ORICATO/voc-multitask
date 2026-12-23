"""Run one E21 forward pass per image, exporting native and paired joint predictions."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from numpy._core.multiarray import scalar
import torch

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"combo3_ep27_512逐类分类阈值校准"/"源码"
sys.path[:0]=[str(SRC),str(HERE.parent/"combo3_ep27_C512_700最终评分")]
from cache_raw import setup
from deliver import export_predictions, save_package
from inference import preprocess
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads
from voc_kd_inputs.overall_rules import apply_cls,apply_seg,prepare

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def cpu(item):
    return {k:item[k].cpu().numpy() for k in ("boxes","scores","labels","class_present","mask")}

@torch.inference_mode()
def main(args):
    setup()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check=sha(args.weights)
    assert check=="0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
    with torch.serialization.safe_globals([(scalar,"numpy.core.multiarray.scalar"),np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType]):
        state=torch.load(args.weights,map_location="cpu",weights_only=True)
    opt=state["args"]
    assert state["epoch"]==20 and opt["epochs"]==50 and opt["canvas"]==512
    params={k:opt[k] for k in ("class_threshold","score_threshold","nms_iou")}
    assert params==dict(class_threshold=.5,score_threshold=.05,nms_iou=.60)
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(state["model"],strict=True)
    model.eval().to(device)
    del state
    ids=args.ids.read_text(encoding="utf-8-sig").split()
    assert len(set(ids))==len(ids)==700
    assert sha(args.ids)=="47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3"
    assert not set(ids).intersection((SRC.parent/"validation_ids.txt").read_text(encoding="utf-8-sig").split())
    assert all((args.images/f"{i}.jpg").is_file() for i in ids)
    args.output.mkdir(exist_ok=False)
    seen=[]
    hook=model.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    rows={"native":[],"joint":[]}
    start=time.monotonic()
    print("E21",device,check,params,flush=True)
    for i in range(0,len(ids),4):
        samples=[preprocess(args.images/f"{sid}.jpg",512) for sid in ids[i:i+4]]
        x,geo=zip(*samples,strict=True)
        outputs=model(torch.stack(x).to(device),list(geo))
        native=model.heads.predict(outputs,list(geo),**params)
        for item,logits,g in zip(native,outputs["segmentation"],geo,strict=True):
            rows["native"].append(cpu(item))
            ctx=prepare(item,logits,g)
            joint={**item,"class_present":apply_cls(ctx,"box_and_mask"),
                   "scores":item["scores"]*(.5+.5*(4*ctx.support).clamp(max=1).sqrt()),
                   "mask":apply_seg(ctx,"image_and_box")}
            rows["joint"].append(cpu(joint))
        if (i+4)%100==0:print(i+4,"/ 700",round(time.monotonic()-start,1),"s",flush=True)
    hook.remove()
    assert seen==[4]*175
    manifest={"weight":"best_epoch21_model.pth","sha256":check,"epoch":21,"train_epochs":50,
              "canvas":512,"params":params,"joint":{"cls":"box_and_mask","box_mask_alpha":.50,"seg":"image_and_box"},
              "precision":"FP32","device":str(device),"n_images":sum(seen),"num_batches":len(seen),"ids_sha256":sha(args.ids),
              "modes":{}}
    for mode,results in rows.items():
        dest=args.output/mode
        assert len(results)==700
        omit=export_predictions(dest/"predictions",results,ids)
        save_package(dest/"predictions")
        arrays={k:np.concatenate([r[k] for r in results]) for k in ("boxes","scores","labels")}
        np.savez_compressed(dest/"raw.npz",ids=ids,counts=[len(r["scores"]) for r in results],
                            classes=np.stack([r["class_present"] for r in results]),**arrays)
        manifest["modes"][mode]={"package_sha256":sha(dest/"predictions.zip"),"raw_sha256":sha(dest/"raw.npz"),
                                 "omitted_boxes":omit}
        print(mode,manifest["modes"][mode],flush=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("ids","images","weights","output"):p.add_argument("--"+arg,type=Path,required=True)
    main(p.parse_args())
