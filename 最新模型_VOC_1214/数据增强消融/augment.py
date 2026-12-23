"""Training transforms. Inference still imports the unmodified data.py."""
import env
import numpy as np
import torch
import cv2
import data

def schedule(mode, region, epoch, rng):
    if mode != 'full':
        return 576, 0.
    if region:
        return (rng.choice([448,512,512,576]) if epoch<=27 else 576,
                .38 if epoch<=26 else .06)
    return (rng.choice([448,512,512,576]), .22) if epoch<=34 else (576,0.)

class TrainData(data.TrainData):
    def __init__(self, fold, mode):
        super().__init__(fold)
        self.mode = mode

    def one(self, idx, side, mosaic, r, zoom=1.):
        if self.mode != 'full':
            assert side==576 and mosaic==0.
        if self.mode != 'none':
            return super().one(idx,side,mosaic,r,zoom)
        x,m,g,cat=self.data[idx]
        frame,valid,(w,h,a,b,ox,oy)=data.resize_eval(x,side)
        mask=np.full((side,side),255,np.uint8)
        mask[oy:oy+b,ox:ox+a]=cv2.resize(m,(a,b),interpolation=cv2.INTER_NEAREST_EXACT)
        box=g*np.array([a/w,b/h,a/w,b/h],np.float32)+np.array([ox,oy,ox,oy],np.float32)
        ok=(box[:,2:]-box[:,:2]).min(1)>2.
        return frame,valid,mask,box[ok],cat[ok],self.y[idx].copy()

def prepare(tup,device,mode):
    if mode!='none':
        return data.prepare(tup,device)
    x,v,m,b,c,y=(z.to(device,non_blocking=True) for z in tup)
    # Consume exactly the four color draws to preserve DropPath and ROI RNG.
    for k in (1,1,1,3):
        torch.rand((len(x),1,1,k),device=device)
    return data.normalize(x)*v[:,None],v,m,b,c,y

def spec(mode):
    from protocol import read
    s=read(env.REF/'recipe/locked.json')
    for section in ('core','extra'):
        s[section]['augmentation']=mode
    if mode!='full':
        s['core'].update(sizes=[576],mosaic=0.)
    return s
