"""Run in a fresh copy. This script never downloads artifacts or opens an external evaluation set."""
from pathlib import Path
import argparse,os,subprocess,sys
from settings import ROOT,WORK,WEIGHT,digest
from checkpoint_id import SHA256
from rstudy import protocol
COMMANDS=[
  "train_micro.py",
  "train_micro.py --epochs 24 --quality --paste --name p2_v2",
  "score_abc.py",
  "tune_c0.py",
  "cache_study.py",
  "cache_study.py --run p2_v2 --epochs 4 8 12 16 24 --only-aux",
  "calibration_train.py --controls",
  "calibration_train.py --run p2_v2 --epochs 4 8 12 16 24",
  "scale_rank.py",
  "compare_dev.py --source raw up2 p2_v1_04 p2_v1_08 p2_v1_12 p2_v1_16 --name dev_v1",
  "compare_dev.py --source p2_v2_04 p2_v2_08 p2_v2_12 p2_v2_16 p2_v2_24 --name dev_v2",
  "scale_score.py",
  "choose.py small",
  "train_pixel.py",
  "study.py development",
  "protocol.py",
  "study.py train jitter",
  "edge_data.py train jitter",
  "edge_train.py",
  "roi_train.py",
  "roi_predict.py",
  "dual.py",
  "mask_compare.py",
  "choose.py fused",
  "fit_dense.py",
  "fit_context.py",
  "fit_focus.py",
  "prepare_dev.py --base --epochs 12 16 20 24 28 32",
  "guard_dev.py",
  "choose.py detector",
  "context_dev.py --epochs 20",
  "focus_dev.py --epochs 20",
  "contour_dev.py",
  "choose.py final",
  "final_lock.py",
  "evaluate_abc.py",
  "paired.py"
]
def launch(mode):
    protocol()
    assert sys.flags.optimize==0
    cut=COMMANDS.index("final_lock.py")+1
    if mode!="review":
        import torch
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        assert digest(WEIGHT)==SHA256
        if (ROOT/"方案锁定.json").exists() or (WORK/"p2_v1"/"history.csv").exists() or (ROOT/"C0.json").exists():
            raise FileExistsError("Use a fresh source directory and E21_WORK")
        from abc_model import REF,REF_SHA
        assert digest(REF)==REF_SHA
    else:
        from final_lock import verify
        verify()
        if (ROOT/"评估"/"scores.json").exists():raise FileExistsError("Use a separate result directory or a fresh copy")
    steps={"fit":COMMANDS[:cut],"review":COMMANDS[cut:],"all":COMMANDS}[mode]
    child_env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"3","MKL_NUM_THREADS":"2","NUMEXPR_NUM_THREADS":"2","PYTHONIOENCODING":"utf-8","PYTHONUTF8":"1"}
    for i,step in enumerate(steps,1):
        print(f"[{i}/{len(steps)}] {step}",flush=True)
        args=step.split()
        assert (ROOT/"源码"/args[0]).exists()
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"源码"/args[0]),*args[1:]],env=child_env,check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("fit","review","all"))
    launch(p.parse_args().mode)
