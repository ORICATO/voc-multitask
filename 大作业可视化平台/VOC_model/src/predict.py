"""Portable inference from one self-contained state dict. No pretraining file or internet required."""
import argparse,time,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from protocol import ROOT,NAMES,save
from unified import Unified,numpy_record
from infer import inputs
from segment import final_prediction
from exports import PredictionZip
FORMAT='VOC-ConvNeXtV2B-20261214-v1'
DEFAULT=ROOT/'model'/'VOC_ConvNeXtV2_Base.pth'
def rgb(image):
    if isinstance(image,np.ndarray):
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:raise ValueError('Expected RGB uint8 [H, W, 3]')
        return image
    if isinstance(image,Image.Image):return np.array(ImageOps.exif_transpose(image).convert('RGB'))
    with Image.open(image) as x:return rgb(x)
class Predictor:
    def __init__(self,path=DEFAULT,device=None):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        if ckpt['format']!=FORMAT or ckpt['classes']!=NAMES:raise ValueError('Invalid checkpoint or category map')
        self.pol=ckpt['policy']
        self.model=Unified(ckpt['width'])
        self.model.load_state_dict(ckpt['model'],strict=True)
        self.model.eval().to(self.device,memory_format=torch.channels_last).requires_grad_(False)
        self.side=int(self.pol['side'])
    @torch.inference_mode()
    def batch(self,images):
        x,v,g=inputs([rgb(i) for i in images],self.side,self.device)
        raw=self.model(x,v,g)
        return [final_prediction(numpy_record(r),self.pol,self.device) for r in raw]
    def predict(self,image):return self.batch([image])[0]
def as_json(r):
    return dict(classes=NAMES,probability=r['prob'].tolist(),present=r['present'].tolist(),positive=[n for n,yes in zip(NAMES,r['present']) if yes],
                coordinates='VOC 1-based inclusive XYXY',boxes=[dict(category=NAMES[int(c)],confidence=float(s),xyxy=[int(x)+1,int(y)+1,int(a),int(b)]) for x,y,a,b,c,s in r['det']])
def main(a):
    torch.set_num_threads(4)
    model=Predictor(a.weights,a.device)
    if a.ids:
        ids=a.ids.read_text(encoding='utf-8-sig').split()
        if not ids or len(ids)!=len(set(ids)) or any(Path(i).name!=i or not i.replace('_','').isalnum() for i in ids):raise ValueError('Malformed ID list')
        pred=PredictionZip(a.output)
        for i in range(0,len(ids),a.batch):
            keys=ids[i:i+a.batch]
            rows=model.batch([a.image/(sid+'.jpg') for sid in keys])
            for sid,r in zip(keys,rows,strict=True):pred.add(sid,r)
        pred.close()
        print('exported',len(ids),a.output)
    else:
        r=model.predict(a.image)
        a.output.mkdir(exist_ok=True,parents=True)
        save(a.output/'prediction.json',as_json(r))
        Image.fromarray(r['mask']).save(a.output/'mask.png')
        print(as_json(r)['positive'],int((r['det'][:,5]>=.5).sum()),'boxes at 0.5')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path,help='image path, or directory of ordered JPEGs with --ids')
    p.add_argument('output',type=Path,help='directory for one image, or zip for --ids')
    p.add_argument('--ids',type=Path);p.add_argument('--weights',type=Path,default=DEFAULT)
    p.add_argument('--device',choices=['cpu','cuda']);p.add_argument('--batch',type=int,default=1)
    main(p.parse_args())
