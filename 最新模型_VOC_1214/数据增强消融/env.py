"""Paths for this experiment. Nothing is written to the reference package."""
import os, sys
from pathlib import Path
BASE = Path(__file__).resolve().parent
HOME = BASE.parent
REF = HOME / "模型与对照" / "VOC_1214"
DATASET = HOME / "复现数据"
PRE = DATASET / "预训练权重"
ARCH = REF / "experiments" / "training" / "Full"
WORK = Path(os.environ.get("AUG_WORK", BASE / "runs")).resolve()
if WORK == BASE or not WORK.is_relative_to(BASE):
    raise ValueError("Use a new subdirectory of this experiment for AUG_WORK")
os.environ.update(VOC_WORK=str(WORK), VOC_DATA=str(DATASET / "VOCdataset"),
                  RT_WEIGHTS=str(PRE / "rtdetrv2_r50vd_6x_coco_ema.pth"))
os.environ.setdefault("OMP_NUM_THREADS","4")
sys.path[1:1] = [str(REF / "src"), str(REF / "local" / "lib")]
MODES = {"A":"none", "B":"basic", "C":"full"}
