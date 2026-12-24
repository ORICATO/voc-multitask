"""Evaluate a primary detection and optionally use its same-class local and auxiliary support."""
import numpy as np
from metrics import pairs

def support(r,p,rule):
    b=r['box'];c=r['cat'];s=r['score'];aux=r['source'].astype(bool)
    wh=np.maximum(1,b[:,2:]-b[:,:2])
    severity=rule.get('refine',0.)
    q=r['rq'];cat=r['roi'][np.arange(len(c)),1+c]
    local=np.clip(np.sqrt(r['support']/.25),0,1)
    global_p=(.25*r['g']+.75*r['l'])
    img=global_p[c]
    base=s*(.62+.23*img+.15*local)
    cross=pairs(b,b)*(c[:,None]==c)*(aux[:,None]!=aux)
    agree=(cross*s[None,:]).max(1,initial=0)
    # Alternate dense proposals do not displace well-supported primary boxes.
    guard=(cross*(~aux[None,:])*(s[None,:]>.12)).max(1,initial=0)
    credit=.28*cat+.28*q[:,2]+.16*q[:,0]+.28*agree
    score=base*np.maximum(.04,.04+credit)**rule.get('verify',0.)
    score[aux]*=rule.get('add',0.)*(.25+.75*credit[aux])*(1.-np.minimum(1,guard[aux]/.55))
    delta=np.clip(r['offset'],-.25,.25)
    amount=severity*(.45+.55*q[:,1])*(1.-.40*q[:,3])
    move=amount[:,None]*delta*np.column_stack([wh,-wh])
    b=(b+move).clip(0,[*r['geo'][:2]]*2)
    if rule.get('vote',False):
        co=cross**4*s[None,:]**2
        total=co.sum(-1,keepdims=True)
        a=.33*np.minimum(1.,total/.18)
        b=b*(1.-a)+a*(co@b)/np.maximum(1e-8,total)
    return b,score
