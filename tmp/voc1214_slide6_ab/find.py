from pathlib import Path
import sys,os,math,csv,json
base=Path(__file__).resolve().parent
proj=base.parents[1]/'最新模型_VOC_1214'
sys.path.insert(0,str(proj/'数据增强消融'))
import env
import numpy as np
from protocol import outer,annotation,NAMES,paths,targets
ids,va=outer(); y=targets(ids)
groups=[[],[],[]]
for j,i in enumerate(ids):
    (h,w),b,c=annotation(i)
    b=b/np.array([w,h,w,h]);xb,yb=((b[:,:2]+b[:,2:])/2).T
    bw,bh=(b[:,2:]-b[:,:2]).T; areas=bw*bh;big=areas.argmax()
    if not (0.62 < h/w < 1.45):continue
    if not (0.055<areas[big]<.71):continue
    if not (y[j,c[big]]==1):continue
    if len(c)==1 and (c[0] in [2,3,5,6,7,9,11,12,13,16,18]):
        if .09<areas[0]<.54 and abs(xb[0]-.5)>.113:
           groups[0].append((abs(xb[0]-.5)+min(.27,areas[0])+.12*(min(w,h)/max(w,h)),i))
    if len(c)==2 and len(set(c))>1 and min(areas)>.027 and min(y[j,c])==1:
        groups[1].append((min(.6,sum(areas))*.42+abs(xb[0]-xb[1])+.18*min(w,h)/max(w,h),i))
    if 1<len(c)<=4 and (max(xb)-min(xb)>.24) and min(y[j,c])==1 and areas[big]>.11 and min(areas)<.16:
        groups[2].append((.75*areas[big]+min(abs(xb[big]-.5),.23)+(.15 if len(set(c))>1 else 0),i))
sel=[]
for g in groups:
    sel.extend([k for _,k in sorted(g,reverse=True) if k not in sel][:32])
print([len(g) for g in groups],len(sel))
(base/'first.json').write_text(json.dumps([{'id':i,'path':str(paths(i)[0])} for i in sel]),'utf8')

