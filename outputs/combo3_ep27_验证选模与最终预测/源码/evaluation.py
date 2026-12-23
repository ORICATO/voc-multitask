import json
import os
from pathlib import Path
import numpy as np


OUT = Path(__file__).resolve().parent.parent


WEIGHT = Path(os.environ.get("VOC_COMBO3_ZIP", OUT/"最终交付(1).zip"))


NAMES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()


def save_json(path, obj):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                                  default=lambda v: v.tolist()), encoding="utf-8")
    pending.replace(path)


def overlaps(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    cross = np.maximum(hi - lo, 0).prod(axis=-1)
    sa = (a[:, 2:] - a[:, :2]).prod(axis=1)
    sb = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return cross / np.maximum(sa[:, None] + sb[None, :] - cross, 1e-9)
