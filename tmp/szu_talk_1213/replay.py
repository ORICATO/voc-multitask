import json
from pathlib import Path
from rmodel import load_r,save_one
import numpy as np
from PIL import Image
net=load_r()
for i in '2008_003379 2010_001131 2010_000588 2008_000923 2008_003691'.split():
 d=Path(i+'_check')
 save_one(net,Path(i+'.jpg'),d,'R')
 p=json.loads((d/'prediction.json').read_text(encoding='utf-8-sig'))
 print(i, p['backbone_passes'],p['labels'], [(k,round(v,5)) for k,v in zip(p['class_names'],p['class_scores']) if k in p['labels'] or k in ['bottle','chair','sofa','car']],[(x['label'],round(x['score'],4)) for x in p['detections'] if x['score']>=0.5])
 if Path(i+'r.bin').exists():print('pixels changed',np.sum(np.array(Image.open(d/'mask.png')).flatten()!=np.fromfile(i+'r.bin',dtype='uint8')))
