"""More robust ranking using training-only rescaled examples; selection on development IDs only."""
from rank import proposals_and_features,calibrated,merge,context_features
import numpy as np

def rank_probs(f,spec,method):
    if method in ("uniform","residual","mix"):
        s=calibrated(f["extra"],spec)
        if method!="uniform":
            u=calibrated(f["extra"],spec["second"])
            if method=="residual":s=u
            else:s=np.maximum(.6*s+.4*u,calibrated(f["X"],{"type":"independent"}))
    else:s=calibrated(f["X"],spec)
    return s

def compute_features(ref,aux,raw=None):
    f=proposals_and_features(ref,aux)
    if raw is not None:f['extra']=context_features(ref,f,raw)
    return f

def extend(ref,aux,raw,method,spec,params):
    f=compute_features(ref,aux,raw if method in ("uniform","residual","mix") else None)
    return merge(ref,f,rank_probs(f,spec,method),**params)
