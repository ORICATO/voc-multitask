import numpy as np
from local_screen import local_score


def routed_score(info,local,policy):
    decisions = np.asarray(policy["choice"],dtype=int)
    values = np.stack([local_score(info,local,r) for r in policy["rules"]],axis=-2)
    return values[..., decisions,np.arange(20)]
