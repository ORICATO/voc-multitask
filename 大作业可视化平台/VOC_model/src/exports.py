"""Course prediction writer and strict reader. The caller supplies exactly the ordered image IDs."""
import io,zipfile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from protocol import NAMES
class PredictionZip:
    def __init__(self,path):
        self.z=zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5)
        self.rows=[[] for _ in NAMES]
    def add(self,sid,r):
        h,w=r['mask'].shape
        assert r['mask'].dtype==np.uint8 and r['mask'].max()<=20
        for a,val in zip(self.rows,r['present'],strict=True):a.append(sid+('  1\n' if val else ' -1\n'))
        tree=ET.Element('annotation');size=ET.SubElement(tree,'size')
        for k,v in zip(('width','height','depth'),(w,h,3)):ET.SubElement(size,k).text=str(v)
        for x,y,a,b,c,sc in r['det']:
            assert 0<=sc<=1 and 0<=c<20 and 0<=x<x+1<a<=w and 0<=y<y+1<b<=h
            obj=ET.SubElement(tree,'object')
            ET.SubElement(obj,'name').text=NAMES[int(c)]
            ET.SubElement(obj,'confidence').text=f'{sc:.12f}'
            box=ET.SubElement(obj,'bndbox')
            for k,v in zip(('xmin','ymin','xmax','ymax'),(x+1,y+1,a,b)):ET.SubElement(box,k).text=str(int(v))
        self.z.writestr(f'predictions/detection/{sid}.xml',ET.tostring(tree,encoding='utf-8',xml_declaration=True))
        data=io.BytesIO()
        Image.fromarray(r['mask']).save(data,format='PNG')
        self.z.writestr(f'predictions/segmentation/{sid}.png',data.getvalue(),compress_type=zipfile.ZIP_STORED)
    def close(self):
        for c,lines in zip(NAMES,self.rows):self.z.writestr(f'predictions/classification/{c}_predictions.txt',''.join(lines).encode('utf-8'))
        self.z.close()
def read_export(path,ids,shapes):
    p=[];det=[];masks=[]
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==len(set(z.namelist()))==20+2*len(ids)
        for c in NAMES:
            lines=z.read(f'predictions/classification/{c}_predictions.txt').decode('utf-8').splitlines()
            assert len(lines)==len(ids) and all(t in (i+'  1',i+' -1') for t,i in zip(lines,ids))
            p.append([line.endswith('  1') for line in lines])
        for sid,(h,w) in zip(ids,shapes,strict=True):
            tree=ET.fromstring(z.read(f'predictions/detection/{sid}.xml'))
            assert tree.tag=='annotation' and [int(tree.findtext('size/'+k)) for k in ('width','height','depth')]==[w,h,3]
            boxes=[]
            for obj in tree.findall('object'):
                x,y,a,b=[int(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
                c=NAMES.index(obj.findtext('name'));score=float(obj.findtext('confidence'))
                assert 1<=x<a<=w and 1<=y<b<=h and 0<=score<=1.
                boxes.append([x-1,y-1,a,b,c,score])
            arr=np.array(boxes,dtype=float).reshape(-1,6)
            assert np.all(np.diff(arr[:,5])<=0)
            det.append(arr)
            with Image.open(io.BytesIO(z.read(f'predictions/segmentation/{sid}.png'))) as img:
                assert img.format=='PNG' and img.mode=='L' and img.n_frames==1
                m=np.array(img)
                assert m.shape==(h,w) and m.dtype==np.uint8 and m.max()<=20
                masks.append(m)
    return np.array(p).T,det,masks
