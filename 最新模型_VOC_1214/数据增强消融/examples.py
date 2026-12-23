"""Generate example tensors with the training interpreter, render with Matplotlib."""
import env
import random,torch,numpy as np
from augment import TrainData,prepare
from protocol import save

def export(out):
    torch.set_num_threads(2)
    ds=TrainData(-1,'none')
    idx=next(i for i,(_,m,b,c) in enumerate(ds.data) if len(c)==1 and .18<((m>0)&(m<21)).mean()<.5)
    def clear_tiles(seed):
        if random.Random(seed).random()>=.22:return False
        ds.mode='full'
        _,_,mask,boxes,cats,_=ds.one(idx,512,.22,random.Random(seed))
        if len(cats)!=4 or len(set(cats))!=4:return False
        centers=(boxes[:,2:]+boxes[:,:2])/2
        return len({(x>256,y>256) for x,y in centers})==4 and (boxes[:,2:]-boxes[:,:2]).min()>65
    seed=next(i for i in range(10000) if clear_tiles(i))
    meta={};samples={}
    for g,mode in env.MODES.items():
        ds.mode=mode
        side=512 if g=='C' else 576
        s=seed if g=='C' else 42
        batch=ds.batch([idx],side,.22 if g=='C' else 0.,s)
        torch.manual_seed(142)
        x,v,m,b,c,y=prepare(batch,'cpu',mode)
        img=(x[0].permute(1,2,0).numpy()*[.229,.224,.225]+[.485,.456,.406]).clip(0,1)
        samples[g]=np.rint(img*255).astype(np.uint8)
        samples[g+'mask']=m[0].numpy()
        meta[g]=dict(main=ds.ids[idx],seed=s,side=side,boxes=b[0].tolist(),classes=c[0].tolist())
    save(out/'样例参数.json',meta)
    np.savez_compressed(env.WORK/'examples.npz',**samples)
if __name__=='__main__':export(env.BASE if env.WORK.name=='runs' else env.WORK)
