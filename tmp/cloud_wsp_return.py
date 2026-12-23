"""Prepare a small Cloud Studio receipt and a portable lossless backbone update bundle."""
from pathlib import Path
import base64
import hashlib
import io
import json
import zipfile
import numpy as np
import torch

root = Path.cwd()
v = json.loads((root/'verification.json').read_bytes())
assert len(v['metrics'])==15
env = json.loads((root/'cloud_environment.json').read_bytes())
boundary = json.loads((root/'boundary.json').read_bytes())
target = json.loads((root/'评估/targets.json').read_bytes())
names = ['small_thin','crowded','confusion','coverage','imaging','task_preserve']
def data(p): return json.loads(p.read_bytes())
summary = {'cloud':env,'verification':v,'boundary':boundary['summary'],'boundary_replay':boundary['ledger_verification'],
           'targets':{'baseline':target['baseline'],**target['edits']},
           'classification_label_conflicts':data(root/'annotation_audit.json')['splits'],
           'scores':{p.stem:data(p) for p in (root/'评估').glob('*.json') if p.name!='targets.json'},
           'weight_metadata':{n:data(root/'权重'/f'{n}.json') for n in names}}
(root/'cloud_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),encoding='utf8')
with zipfile.ZipFile(root/'cloud_brief.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in (root/'cloud_summary.json',root/'verification.json',root/'cloud_environment.json',root/'boundary.json',
              root/'annotation_audit.json',root/'评估/targets.json',*sorted((root/'评估').glob('*_clean.json')),
              *sorted((root/'校准').glob('*.json')), *sorted((root/'权重').glob('*.json'))):
        z.write(p,p.relative_to(root))
    z.write(root/'cloud.log','cloud.log')
(root/'cloud_brief.b64.txt').write_text(base64.b64encode((root/'cloud_brief.zip').read_bytes()).decode(),encoding='ascii')
print('BRIEF_READY', (root/'cloud_brief.zip').stat().st_size, flush=True)
base=torch.load('/workspace/voc_epoch21_verify_20261204/best_epoch21_model.pth',map_location='cpu',weights_only=True)['model']
with zipfile.ZipFile(root/'cloud_portable.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    z.write(root/'cloud_results.zip','cloud_results.zip')
    z.write(root/'cloud_brief.zip','cloud_brief.zip')
    for n in names:
        state=torch.load(root/'权重'/f'{n}.pth',map_location='cpu',weights_only=True)['model']
        for k in summary['weight_metadata'][n]['changes']:
            a=base[k].numpy().ravel(); b=state[k].numpy().ravel()
            i=np.flatnonzero(a!=b).astype('int32')
            stream=io.BytesIO();np.savez(stream,index=i,value=b[i],shape=base[k].shape,
                  tensor_sha256=hashlib.sha256(b.tobytes()).hexdigest())
            z.writestr(f'patches/{n}/{k}.npz',stream.getvalue())
print('PORTABLE_READY', (root/'cloud_portable.zip').stat().st_size, flush=True)
