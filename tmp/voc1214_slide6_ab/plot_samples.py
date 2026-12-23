from pathlib import Path
import sys,json,os
root=Path(__file__).resolve().parent
proj=root.parents[1]/'最新模型_VOC_1214'
sys.path.insert(0,str(proj/'数据增强消融'))
os.environ['MPLCONFIGDIR']=str(root/'plotconfig')
import env
import numpy as np
from protocol import outer,NAMES,targets
import figures
env.MODES={'A':'none','B':'basic'}
rows=json.loads((root/'pairs.json').read_text('utf8'))
for row in rows:
    k=row['name']
    if k not in ['10_0','21_0','29_0','42_0','44_0','37_0','16_0','63_0']:continue
    dest=root/k
    dest.mkdir(exist_ok=True)
    env.WORK=dest
    data={};meta={}
    for g in 'AB':
        data[g]=np.fromfile(root/f'{k}{g}.bin',np.uint8).reshape((576,576,3))
        data[g+'mask']=np.fromfile(root/f'{k}{g}.mask',np.uint8).reshape((576,576))
        meta[g]=dict(main=row['id'],seed=row['seed'],side=576,boxes=row[g]['boxes'],classes=[NAMES.index(cat) for cat in row[g]['classes']])
    np.savez_compressed(dest/'examples.npz',**data)
    (dest/'样例参数.json').write_text(json.dumps(meta,indent=2),'utf8')
    figures.examples(dest)
    print(k,row['id'],[[int((data[g+'mask']==j+1).sum()) for j in meta[g]['classes']] for g in 'AB'])

