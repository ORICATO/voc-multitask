"""Synchronized RGB, boxes, semantic masks and visibility-aware image labels."""
import math,random
import cv2,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
from protocol import load,targets,split

cv2.setNumThreads(1)
PAD=(124,116,104)
def resize_eval(x,side):
    h,w=x.shape[:2];s=side/max(h,w)
    a,b=round(w*s),round(h*s)
    dx,dy=(side-a)//2,(side-b)//2
    img=np.full((side,side,3),PAD,np.uint8);valid=np.zeros((side,side),np.uint8)
    img[dy:dy+b,dx:dx+a]=cv2.resize(x,(a,b),interpolation=cv2.INTER_CUBIC)
    valid[dy:dy+b,dx:dx+a]=1
    return img,valid,(w,h,a,b,dx,dy)
def normalize(x):
    return ((x.float()/255.-x.new_tensor([.485,.456,.406],dtype=torch.float32))/x.new_tensor([.229,.224,.225],dtype=torch.float32)).permute(0,3,1,2)
class TrainData:
    def __init__(self,fold):
        self.ids,_=split(fold)
        self.y=targets(self.ids)
        with ThreadPoolExecutor(max_workers=5) as pool:
            self.data=list(pool.map(load,self.ids))
        self.rare=np.nonzero((self.y[:,(self.y==1).sum(0)<len(self.ids)*.055]==1).any(1))[0].tolist()
    def one(self,idx,side,mosaic,r,zoom=1.0):
        u=r.uniform
        if r.random()<mosaic:
            dx=round(side*u(.4,.6));dy=round(side*u(.4,.6))
            panels=[(0,0,dx,dy),(dx,0,side,dy),(0,dy,dx,side),(dx,dy,side,side)]
        else:panels=[(0,0,side,side)]
        frame=np.full((side,side,3),PAD,np.uint8)
        mask=np.full((side,side),255,np.uint8)
        valid=np.zeros((side,side),np.uint8)
        boxes=[];tags=[];label=np.full(20,-1,np.int8)
        for j,(x0,y0,x1,y1) in enumerate(panels):
            i=idx if j==0 else (r.choice(self.rare) if r.random()<.45 else r.randrange(len(self.data)))
            x,m,g,cat=self.data[i];h,w=x.shape[:2]
            tw,th=x1-x0,y1-y0
            scale=min(tw/w,th/h)
            if j or len(panels)>1:scale*=u(1.0,1.55)
            elif r.random()<.84:scale*=math.exp(u(-.33,.435)*zoom)
            aspect=math.exp(u(-.095,.095)*zoom) if r.random()<.75 else 1.
            a,b=max(2,round(w*scale*aspect)),max(2,round(h*scale/aspect))
            fx,fy=(.5,.5) if r.random()<.23 else (u(0,1),u(0,1))
            ox,oy=round((tw-a)*fx),round((th-b)*fy)
            img=cv2.resize(x,(a,b),interpolation=cv2.INTER_CUBIC if r.random()<.45 else cv2.INTER_LINEAR)
            seg=cv2.resize(m,(a,b),interpolation=cv2.INTER_NEAREST_EXACT)
            box=g*np.array([a/w,b/h,a/w,b/h],np.float32)
            if r.random()<.5:
                img=img[:,::-1];seg=seg[:,::-1]
                box[:,::2]=a-box[:,2::-2]
            sy,sx=max(0,-oy),max(0,-ox)
            ly,lx=y0+max(0,oy),x0+max(0,ox)
            hh,ww=min(b,th),min(a,tw)
            frame[ly:ly+hh,lx:lx+ww]=img[sy:sy+hh,sx:sx+ww]
            mask[ly:ly+hh,lx:lx+ww]=seg[sy:sy+hh,sx:sx+ww]
            valid[ly:ly+hh,lx:lx+ww]=1
            base=(box[:,2:]-box[:,:2]).prod(1).clip(min=1)
            box[:,::2]=(box[:,::2]+ox).clip(0,tw)+x0
            box[:,1::2]=(box[:,1::2]+oy).clip(0,th)+y0
            span=box[:,2:]-box[:,:2];frac=span.prod(1)/base
            ok=(span.min(1)>2.0)&(frac>.18)
            boxes.append(box[ok]);tags.append(cat[ok])
            y=self.y[i].copy()
            if a>tw or b>th:
                # A cut object without enough visible area is ambiguous for the image task.
                y[cat]=0
                keep=cat[ok&(frac>.42)]
                y[keep]=self.y[i,keep]
            label=np.maximum(label,y)
        return frame,valid,mask,np.concatenate(boxes),np.concatenate(tags),label
    def batch(self,group,side,mosaic,seed,zoom=1.0):
        r=random.Random(seed)
        x,v,m,bb,cc,labels=zip(*(self.one(i,side,mosaic,r,zoom) for i in group))
        n=max(1,max(map(len,cc)))
        b=np.zeros((len(x),n,4),np.float32);c=np.full((len(x),n),-1,np.int64)
        for k,(g,t) in enumerate(zip(bb,cc)):
            b[k,:len(t)]=g;c[k,:len(t)]=t
        return tuple(torch.from_numpy(np.stack(arr)) for arr in (x,v,m,b,c,labels))
def prepare(tup,device):
    x,v,m,b,c,y=(z.to(device,non_blocking=True) for z in tup)
    def rand(k=1):return torch.rand((len(x),1,1,k),device=device)
    x=x.float()/255.
    contrast=.80+.4*rand();sat=.68+.64*rand()
    x=torch.lerp(x.mean(3,keepdim=True),x,sat)
    x=((x-.45)*contrast+.45)*(.84+.32*rand())*(.92+.16*rand(3))
    x=((x.clamp_(0,1)-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225]))*v[...,None]
    return x.permute(0,3,1,2),v,m,b,c,y
