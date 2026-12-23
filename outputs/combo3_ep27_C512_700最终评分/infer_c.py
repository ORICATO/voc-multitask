"""One frozen 512 joint recipe. No annotation input."""
import hashlib, json, sys, argparse, zipfile
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "combo3_ep27_512逐类分类阈值校准" / "源码"
sys.path.insert(0,str(SRC))
from cache_raw import setup
from deliver import export_predictions,save_package
from inference import extract_batch,model_required,postprocess,preprocess,read_locked
from predict_one import load_weights
from run_combo3 import SHA256

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--ids",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--save",type=Path,required=True)
    args=parser.parse_args()
    root=args.save
    cfg=json.loads((HERE/"C.json").read_text(encoding="utf-8"))
    assert digest(HERE/"C.json")=="f5a10f7381c8c3a7362b05a4d712fc1a6bdf4a2c058552c0e36efd0a7264cd34"
    assert cfg==read_locked()["C"] and cfg["size"]==512 and not model_required({"C":cfg})
    assert digest(args.ids)=="47ff7ab509e68898e04135dda7c501a9ce56c36464b22dfa13cae99de91ef5e3"
    ids=args.ids.read_text(encoding="utf-8-sig").split()
    assert len(set(ids))==len(ids)==700
    assert all((args.images/(i+".jpg")).is_file() for i in ids)
    assert not set(ids).intersection((SRC.parent/"validation_ids.txt").read_text(encoding="utf-8-sig").split())
    setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_weights(args.checkpoint,device).eval()
    root.mkdir(exist_ok=False)
    seen=[]
    hook=model.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    result=[]
    print("C locked",cfg["classification"]["thresholds"],device)
    for i in range(0,700,4):
        samples=[preprocess(args.images/f"{sid}.jpg",512) for sid in ids[i:i+4]]
        result.extend(postprocess(extract_batch(model,samples),{"C":cfg},{},device)["C"]["joint"])
        if len(result)%100==0:print("C",len(result),"/700",flush=True)
    hook.remove()
    assert seen==[4]*175 and len(result)==700
    scores=np.stack([r["class_probabilities"] for r in result])
    np.testing.assert_array_equal(scores>=cfg["classification"]["thresholds"],np.stack([r["class_present"] for r in result]))
    arrays={k:np.concatenate([r[k] for r in result]) for k in ("boxes","labels","scores")}
    np.savez_compressed(root/"raw.npz",ids=ids,probs=scores,counts=[len(r["scores"]) for r in result],**arrays)
    omitted=export_predictions(root/"predictions",result,ids)
    save_package(root/"predictions")
    log={"recipe":"C","size":512,"mode":"joint","device":str(device),"n_images":len(result),"batches":len(seen),
         "checkpoint_sha256":SHA256,"config_sha256":digest(HERE/"C.json"),"ids_sha256":digest(args.ids),
         "raw_sha256":digest(root/"raw.npz"),"package_sha256":digest(root/"predictions.zip"),"omitted_boxes":omitted}
    (root/"manifest.json").write_text(json.dumps(log,indent=2),encoding="utf-8")
    print(log)
