"""Reproduce any locked recipe on one image, without dataset labels or a cache."""
import hashlib

import numpy as np
import torch
from numpy._core.multiarray import scalar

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


if __name__=="__main__":
    from detect import main
    main()
