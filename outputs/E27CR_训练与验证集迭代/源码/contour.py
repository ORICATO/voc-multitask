"""Spatially bounded fusion of local foreground with an optional context vote."""
import torch
from torch.nn import functional as F
def context_vote(alt,ref):
    p=(alt/2).softmax(0)
    weight=torch.as_tensor(ref["class_probabilities"],dtype=alt.dtype,device=alt.device)[:,None,None]
    return (5.*(p[1:]-p[:1]))*(.35+.65*weight)

def map_bank(z,roi,alt):
    pos,neg,cover=roi
    # Changes are attenuated when the baseline assigns a different foreground category.
    bg=z[0:1]
    dominant=z[1:].amax(0,keepdim=True)
    protect=1.-((dominant-z[1:])/4.).clamp(0,1)*((dominant-bg)/3.).clamp(0,1)
    amount=(pos>.2).sum((1,2),keepdim=True)/((cover>.2).sum((1,2),keepdim=True)+.01)
    stable=amount.clamp(0,1).sqrt()
    change=(pos.clamp(0,1)**1.5)
    agree=((alt[1:]-alt[:1])/6).sigmoid()
    return dict(raw=pos,protected=pos*protect,positive=change*protect,
                selective=change*stable,confirmed=pos*agree,independent=pos*stable,
                strict=change*protect*agree,interior=pos*(.25+.75*stable)*protect)
def corrected(z,cue,aux,cfg):
    v=z.clone()
    if cfg["weight"]:v[1:]+=cfg["weight"]*cue
    if cfg["vote"]:v[1:]+=cfg["vote"]*aux
    if cfg["bias"]:v[0]+=cfg["bias"]
    return v

