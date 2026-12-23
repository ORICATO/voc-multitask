"""Protocol. Only the original train/validation directory and fixed lists are used."""
from pathlib import Path
import os,json,hashlib
import numpy as np
from settings import ROOT,WORK,DATA,NAMES,ZH,ids,check_splits,digest,image_path,annotation,area512,read,write
from protocol import foreground,seg_target,dsummary,save_csv,mask_scores,confusion,average_f1,ap_for_boxes
from val_metrics import overlaps,match_one_image
WEIGHT=Path(os.environ.get("PLUS_WEIGHT",ROOT/"E27C-Splus.pth"))
SHA="9e11e7545e0d8d80a33c248b4916309189171e07c97ae87c22c8ef57395406f5"
LISTS={"train":"7de7fdd721e3ac745d858c78d9d4f37a072fc727c27ba93ecff4220099460d26",
"development":"33ebb23dc38fd378fec24e3a5bb1b80cfb855d52a7a843199e69acfeb5f9579e",
"review":"f66d07f752cf32cd494d742311085d29c686aa25ccf886ffabde2352313f52e9",
"validation":"19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"}
def protocol():
    check_splits()
    for k,h in LISTS.items():
        assert digest(ROOT/(k+"_ids.txt"))==h
    assert (DATA/"trainval"/"trainval_images").is_dir()
    assert len(set(ids("train"))&set(ids("validation")))==0

def frozen_plus(device):
    import torch
    from plus import load_plus
    if digest(WEIGHT)!=SHA:raise ValueError("Frozen S+ checkpoint changed")
    n=load_plus(WEIGHT,device)
    assert n.selection["primary"]=="S+" and not any(p.requires_grad for p in n.parameters())
    return n

def bank(name,sid):
    with np.load(WORK/name/(sid+'.npz'),allow_pickle=False) as db:return {k:db[k] for k in db.files}
def put(name,sid,**data):
    folder=WORK/name
    folder.mkdir(exist_ok=True,parents=True)
    f=folder/(sid+'.tmp.npz')
    np.savez(f,**data)
    f.replace(folder/(sid+".npz"))
def visible(shape,boxes):
    h,w=map(int,shape)
    return boxes.clip(0,[w,h,w,h]).astype(np.float32)
def dev_set():
    protocol()
    keys=ids("development")
    return keys,[bank("base",sid) for sid in keys],[annotation(i) for i in keys]

