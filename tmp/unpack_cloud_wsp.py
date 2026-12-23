"""Verify the downloaded Cloud Studio evidence and reconstruct the exact edited tensors."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]/"outputs/联合推理_骨干权重编辑/CloudStudio_T4"
BASE=Path(__file__).resolve().parent/"epoch21_cloud_review/best_epoch21_model.pth"
def extract(z,folder):
    for m in z.infolist():
        p=(folder/m.filename).resolve()
        if not p.is_relative_to(folder.resolve()) or m.file_size>100_000_000:
            raise ValueError(m.filename)
        if m.is_dir():
            p.mkdir(parents=True,exist_ok=True)
        else:
            p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(m))
def main():
    cli=argparse.ArgumentParser();cli.add_argument("archive",type=Path);args=cli.parse_args()
    ROOT.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None
        if 'cloud_results.zip' not in z.namelist():
            extract(z, ROOT);return
        for name in ('cloud_results.zip','cloud_brief.zip'):
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as inner:
                assert inner.testzip() is None
                extract(inner,ROOT)
        summary=json.loads((ROOT/'cloud_summary.json').read_bytes())
        with BASE.open('rb') as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==summary['verification']['base_sha256']
        checkpoint=torch.load(BASE,map_location='cpu',weights_only=True)
        rep={}
        for edit,meta in summary['weight_metadata'].items():
            state=dict(checkpoint['model'])
            for key, change in meta['changes'].items():
                assert key.startswith('backbone.')
                raw=z.read(f'patches/{edit}/{key}.npz')
                with np.load(io.BytesIO(raw),allow_pickle=False) as diff:
                    tensor=state[key].clone()
                    data=tensor.numpy().ravel()
                    ids=diff['index']; values=diff['value']
                    assert int(change['changed'])==len(ids)==len(set(ids.tolist()))
                    assert (ids>=0).all() and (ids<len(data)).all()
                    data[ids]=values
                    assert hashlib.sha256(data.tobytes()).hexdigest()==str(diff['tensor_sha256'])
                    state[key]=tensor
            path=ROOT/'权重'/f'{edit}.pth'
            params={'model':state,'args':checkpoint['args'],'epoch':checkpoint['epoch'],
                    'backbone_edit':edit,'source_sha256':meta['base_sha256'],
                    'joint_recipe':{'cls':'box_and_mask','det':'box_mask','seg':'image_and_box'}}
            torch.save(params,path)
            loaded=torch.load(path,map_location='cpu',weights_only=True)['model']
            assert state.keys()==loaded.keys() and all(torch.equal(v,loaded[k]) for k,v in state.items())
            rep[edit]={'tensor_equivalence_to_cloud':True,'cloud_file_sha256':meta['sha256']}
        (ROOT/'local_weight_reconstruction.json').write_text(json.dumps(rep,indent=2),encoding='utf8')
if __name__=='__main__':main()
