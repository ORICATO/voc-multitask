"""Reproduce any locked recipe on one image, without dataset labels or a cache."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import scalar

from cache_raw import setup
from evaluation import NAMES, OUT, WEIGHT, save_json
from inference import extract_batch, model_required, postprocess, preprocess, read_locked
from quality import load_models
from run_combo3 import SHA256, load_model
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads


def load_weights(path,device):
    if path.suffix.lower()==".zip":
        return load_model(path,device)[0]
    with path.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=SHA256:
            raise ValueError("This recipe expects the original INIT-KD-FULLNEW_ep27 checkpoint")
    allowed=[(scalar,"numpy.core.multiarray.scalar"),np.dtype,np.dtypes.Float64DType,
             np.dtypes.Float32DType,np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        state=torch.load(path,map_location="cpu",weights_only=True)
    if state["epoch"]!=26:
        raise ValueError("Unexpected checkpoint epoch")
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(state["model"],strict=True)
    return model.eval().to(device)


def run():
    plans=read_locked()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe",choices=list(plans),default="all_576")
    parser.add_argument("--checkpoint",type=Path,default=WEIGHT,help="Original ep27 .pth or final delivery ZIP")
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    setup()
    device=torch.device(args.device)
    model=load_weights(args.checkpoint,device)
    chosen={args.recipe:plans[args.recipe]}
    quality=load_models() if model_required(chosen) else {}
    sample=preprocess(args.image,chosen[args.recipe]["size"])
    calls=[]
    hook=model.backbone.register_forward_hook(lambda *_:calls.append(1))
    try:
        output=postprocess(extract_batch(model,[sample]),chosen,quality,device)[args.recipe]
    finally:
        hook.remove()
    assert len(calls)==1
    args.output.mkdir(parents=True,exist_ok=False)
    from PIL import Image
    for mode in ("native","joint"):
        prediction=output[mode][0]
        Image.fromarray(prediction["mask"]).save(args.output/f"{mode}.png")
        labels=[n for n,flag in zip(NAMES,prediction["class_present"]) if flag]
        records=[{"label":NAMES[int(prediction["labels"][i])-1],"score":float(prediction["scores"][i]),
                  "xyxy":prediction["boxes"][i].tolist()}
                 for i in np.argsort(-prediction["scores"],kind="stable")]
        thresholds=chosen[args.recipe]["classification"]["thresholds"] if mode=="joint" else [.5]*20
        save_json(args.output/f"{mode}.json",{"recipe":args.recipe,"mode":mode,"class_names":NAMES,
                  "class_scores":prediction["class_probabilities"],"thresholds":thresholds,"labels":labels,
                  "detections":records,"coordinate_system":"continuous XYXY, original image",
                  "backbone_passes":len(calls)})
        print(args.recipe,mode,labels,len(records),"boxes",flush=True)


if __name__=="__main__":
    run()
