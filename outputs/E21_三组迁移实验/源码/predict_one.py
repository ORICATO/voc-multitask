"""Reproduce any locked recipe on one image, without dataset labels or a cache."""
import hashlib

import numpy as np
import torch
from numpy._core.multiarray import scalar

from checkpoint_id import SHA256
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads


def load_weights(path,device):
    with path.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest()!=SHA256:
            raise ValueError("This recipe expects the original best_epoch21_model checkpoint")
    allowed=[(scalar,"numpy.core.multiarray.scalar"),np.dtype,np.dtypes.Float64DType,
             np.dtypes.Float32DType,np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        state=torch.load(path,map_location="cpu",weights_only=True)
    if state["epoch"]!=20:
        raise ValueError("Unexpected checkpoint epoch")
    model=MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    model.load_state_dict(state["model"],strict=True)
    return model.eval().to(device)


