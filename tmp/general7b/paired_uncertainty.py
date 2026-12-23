"""Paired image bootstrap for the locked segmentation mIoU on held images."""
from pathlib import Path
import json,sys
import numpy as np

root=Path(sys.argv[1]);out=root/'output'; stats={};n_resamples=5000;seed=20261205
for version in ('baseline','selected'):
    rows=[json.loads(line) for line in (out/(version+'_hold.jsonl')).read_bytes().splitlines()]
    stats[version]={}
    for key in ('identity','image_and_box'):
        mat=np.zeros((len(rows),21,21),dtype=np.int64)
        for i,row in enumerate(rows):
            index,counts=row['seg'][key];mat[i].flat[index]=counts
        diag=np.diagonal(mat,axis1=1,axis2=2); union=mat.sum(1)+mat.sum(2)-diag
        stats[version][key]=(diag,union)
    ids=[r['id'] for r in rows]
    if version=='baseline': baseline_ids=ids
    else: assert ids==baseline_ids
rng=np.random.default_rng(seed);result={};n=len(ids)
assert n==158
# Integer image multiplicities shared by both versions preserve the paired design.
counts=rng.multinomial(n, np.ones(n)/n,size=n_resamples)
for key in ('identity','image_and_box'):
    values={}
    for version in stats:
        d,u=stats[version][key];rd,ru=counts@d,counts@u
        values[version]=np.nanmean(np.divide(rd,ru,out=np.full(rd.shape,np.nan),where=ru>0),axis=1)
    diff=100*(values['selected']-values['baseline'])
    result[key]=np.quantile(diff,[.025,.5,.975]).tolist()
record=dict(groups=n,units='paired images',resamples=n_resamples,seed=seed,quantile_order=[.025,.5,.975],difference_mIoU_percentage_points=result)
(root/'分割留出集配对区间.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(record))
