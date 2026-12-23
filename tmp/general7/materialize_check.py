"""Rebuild the selected state into the standard course checkpoint and verify every tensor."""
from pathlib import Path
import hashlib, json, os, sys
import torch

base,patch,dest=map(Path,sys.argv[1:4])
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def check(ok,msg):
    if not ok: raise ValueError(msg)

edit=torch.load(patch,map_location='cpu',weights_only=True)
check(edit['base_sha256']==digest(base),'base hash')
source=torch.load(base,map_location='cpu',weights_only=True)
touched=[]; detail={}
for key,value in edit['delta'].items():
    prev=source['model'][key]
    check(prev.is_floating_point() and prev.shape==value.shape and torch.isfinite(value).all(),'invalid edit '+key)
    new=(prev.float()+value.float()).to(prev.dtype)
    diff=int(torch.count_nonzero(prev!=new))
    if diff:
        touched.append(key)
        detail[key]={'changed_elements': diff, 'shape':list(prev.shape),'delta_l2':value.float().norm().item()}
    source['model'][key]=new
if not touched:
    print('Identity won, base weights are directly usable.')
    sys.exit(0)
source['general7_edit']={'candidate':edit['candidate'],'base_sha256':edit['base_sha256'],'patch_sha256':digest(patch)}
check(not dest.exists(), 'checkpoint already exists')
tmp=dest.with_suffix('.partial'); check(not tmp.exists(),'stale partial')
torch.save(source,tmp)
del source
loaded=torch.load(tmp,map_location='cpu',weights_only=True)['model']; orig=torch.load(base,map_location='cpu',weights_only=True)['model'];check(loaded.keys()==orig.keys(),'state keys')
for key,t in orig.items():
    expect=(t.float()+edit['delta'][key].float()).to(t.dtype) if key in edit['delta'] else t
    check(torch.equal(loaded[key],expect),key)
tmp.rename(dest)
print(json.dumps({'candidate':edit['candidate'],'state_tensors':len(orig),'changed':detail,'checkpoint':dest.name,'sha256':digest(dest),'all_tensors_exact':True},ensure_ascii=False,indent=2))

