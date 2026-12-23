"""Batch inference from a course image directory and ID list, without access to annotations."""
import argparse
from pathlib import Path

import torch

from cache_raw import setup
from deliver import export_predictions, save_package
from inference import extract_batch, model_required, postprocess, preprocess, read_locked
from predict_one import load_weights
from quality import load_models


def main():
    plans=read_locked()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--recipe",choices=list(plans),default="all_576")
    parser.add_argument("--images",required=True,type=Path)
    parser.add_argument("--ids",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    ids=args.ids.read_text(encoding="utf-8-sig").split()
    if not ids or len(ids)!=len(set(ids)) or any(Path(i).name!=i or not (args.images/f"{i}.jpg").is_file() for i in ids):
        parser.error("Expected unique image IDs with a matching JPEG file for each ID")
    if args.output.exists():
        parser.error("Choose a new output directory")
    setup()
    device=torch.device(args.device)
    model=load_weights(args.checkpoint,device)
    plan={args.recipe:plans[args.recipe]}
    quality=load_models() if model_required(plan) else {}
    predictions=[]
    for offset in range(0,len(ids),4):
        batch=[preprocess(args.images/f"{sid}.jpg",plans[args.recipe]["size"]) for sid in ids[offset:offset+4]]
        raw=extract_batch(model,batch)
        predictions.extend(postprocess(raw,plan,quality,device)[args.recipe]["joint"])
    folder=args.output/"predictions"
    dropped=export_predictions(folder,predictions,ids)
    save_package(folder)
    print("Predictions",len(predictions),"images, omitted degenerate integer boxes",dropped,flush=True)


if __name__=="__main__":
    main()
