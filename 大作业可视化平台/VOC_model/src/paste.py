"""Object copy-paste ablation. Cutouts are constructed exclusively from the current fit IDs."""
import random
import numpy as np
import cv2
from data import TrainData
class PasteData(TrainData):
    def __init__(self,fold):
        super().__init__(fold)
        self.bank=[[] for _ in range(20)]
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
        for i,(x,m,b,c) in enumerate(self.data):
            h,w=m.shape
            for box,label in zip(b,c):
                if self.y[i,label]!=1 or (c==label).sum()!=1:continue
                l,t,r,d=box.astype(int)
                if min(l,t,w-r,h-d)<2 or min(r-l,d-t)<28:continue
                seg=(m[t:d,l:r]==label+1).astype(np.uint8)
                if not .13<seg.mean()<=1.:continue
                ys,xs=np.where(seg)
                if np.ptp(xs)<.72*(r-l) or np.ptp(ys)<.72*(d-t):continue
                obj=cv2.dilate(seg,kernel)
                alpha=cv2.GaussianBlur(obj.astype(np.float32),(5,5),.9)
                cut=np.where(seg,label+1,255).astype(np.uint8)
                self.bank[label].append((x[t:d,l:r],alpha,cut))
        self.eligible=[i for i,lst in enumerate(self.bank) if lst]
        print('Paste pool', [len(b) for b in self.bank],flush=True)
    def one(self,idx,side,mosaic,r,zoom=1.):
        x,v,m,b,c,y=super().one(idx,side,mosaic,r,zoom)
        # Preserve the shared augmentation stream of subsequent examples in the batch.
        state=r.getstate()
        seed=r.getrandbits(64)
        r.setstate(state)
        r=random.Random(seed^0x5dd08)
        if zoom<.8 or r.random()>.40:return x,v,m,b,c,y
        target=r.choice(self.eligible)
        patch,alpha,cut=r.choice(self.bank[target])
        oh,ow=cut.shape
        w0=np.exp(r.uniform(np.log(.085),np.log(.395)))
        scale=side*w0/max(oh,ow)
        a,h=max(8,round(ow*scale)),max(8,round(oh*scale))
        for _ in range(10):
            l=r.randrange(side-a);t=r.randrange(side-h)
            if not v[t:t+h,l:l+a].all():continue
            box=np.array([l,t,l+a,t+h],np.float32)
            overlap=(np.minimum(box[2:],b[:,2:])-np.maximum(box[:2],b[:,:2])).clip(min=0).prod(1)
            areas=(b[:,2:]-b[:,:2]).prod(1)
            if (overlap>np.minimum(.15*areas,.62*a*h)).any():continue
            if r.random()<.5:
                patch=patch[:,::-1];alpha=alpha[:,::-1];cut=cut[:,::-1]
            rgb=cv2.resize(patch,(a,h),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            opacity=cv2.resize(alpha,(a,h),interpolation=cv2.INTER_LINEAR)[:,:,None]
            cm=cv2.resize(cut,(a,h),interpolation=cv2.INTER_NEAREST_EXACT)
            window=x[t:t+h,l:l+a]
            window[:]=(rgb*opacity+window*(1-opacity)).clip(0,255).astype(np.uint8)
            m[t:t+h,l:l+a]=np.where(opacity[:,:,0]>.25,cm,m[t:t+h,l:l+a])
            y[target]=1
            b=np.vstack([b,box]);c=np.append(c,target)
            break
        return x,v,m,b,c,y
