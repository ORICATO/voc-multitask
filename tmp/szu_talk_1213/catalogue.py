from pathlib import Path
import numpy as np,os,xml.etree.ElementTree as ET
from PIL import Image
from collections import defaultdict
root=Path(os.environ['ROOTVOC'])
p=defaultdict(list)
tr=Path(os.environ['TRFILE']).read_text(encoding="utf-8-sig").split()
for i in tr:
 tree=ET.parse(root/f"trainval_annotations/{i}.xml")
 cats=set(x.findtext("name") for x in tree.findall("object"))
 h=int(tree.findtext("size/height"));w=int(tree.findtext("size/width"))
 if len(cats)==1 and 1.28<w/h<1.6:
  category=list(cats)[0]
  q=np.asarray(Image.open(root/f'trainval_segmentations/{i}.png'))
  area=np.mean((q>0)&(q<255))
  if .18<area<.70:
   rgb=np.asarray(Image.open(root/f"trainval_images/{i}.jpg").convert("RGB").resize((64,45)),dtype=float)
   p[category].append((round(rgb.std()+np.mean(rgb.max(2)-rgb.min(2))/2-abs(.42-area)*45,1),i))
for n,a in sorted(p.items()):print(n,*(i for q,i in sorted(a,reverse=True)[:3]))
