
import sys,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
MODEL=BASE.parent/'模型与对照/VOC_1214'
sys.path[:0]=[str(MODEL/'src'),str(MODEL/'local/lib')]
os.environ['VOC_DATA']=str(BASE.parent/'复现数据/VOCdataset')
import sys,io,csv,hashlib,zipfile,os,base64,json
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import ROOT,load,read,sha,outer,targets,save,table,paths,NAMES
from exports import read_export
from metrics import pairs,match,ious,confusion,report
D=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'重新计分'
T=Path(__file__).parent
CN='飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视'.split()
def names(a):return '、'.join(CN[i] for i in a) or '无'
def details(r,g):
    b,c=g
    d=r[r[:,5]>=.5]
    hits=match(d,g)
    ix=match(r,g)
    mi=pairs(r[:,:4],b)*(r[:,4,None]==c)
    scores=[]
    for i,k in enumerate(c):
        good=np.where(ix==i)[0]
        allsame=mi[:,i]
        scores.append(dict(cat=int(k),iou=round(float(allsame[:len(d)].max(initial=0)),5),potential=round(float(allsame.max(initial=0)),5),conf=float(r[good[0],5]) if len(good) else None))
    tp=int((hits>=0).sum());fp=len(d)-tp;fn=len(c)-tp
    return dict(det=[[int(a),int(b),int(x),int(y),int(k),float(s),int(j)] for (a,b,x,y,k,s),j in zip(d,hits)],tp=tp,fp=fp,fn=fn,strict=int((match(d,g,.75)>=0).sum()),miss=[int(i) for i in range(len(c)) if i not in hits],all50=int((ix>=0).sum()),all75=int((match(r,g,.75)>=0).sum()),best=scores)
def delta(old,new):
    a=old['err']-new['err']
    b=new['tp']-old['tp'];c=old['fp']-new['fp']
    det='改善' if b>=0 and c>=0 and b+c>0 else '退步' if b<=0 and c<=0 and b+c<0 else '持平' if b==c==0 else '有取舍'
    f=new['miou']-old['miou']
    return ['改善' if a>0 else '退步' if a<0 else '持平',det,'改善' if f>=.05 else '退步' if f<=-.05 else '变化较小',round(100*f,5)]
def main():
    old=read(ROOT/'comparison/paired.json')
    e21=BASE
    t,ids=outer();y=targets(ids)
    assert len(set(ids))==315
    info=read(e21/'E21系列导出核验.json')['C']
    obs=read(T/'基础三头核验.json')
    packs=[('VOC_1214',ROOT/'validation/predictions.zip',old['after_sha256'],old['after']),('E27C-R',ROOT.parent/'E27CR_训练与验证集迭代/评估/验证集315预测.zip',old['before_sha256'],old['before']),('基础三头',T/'基础三头_验证315.zip',obs['archive'],obs['scores']),('E21-C',e21/'E21-C_验证315.zip',info['sha256'],info)]
    sources=[load(sid) for sid in ids];gt=[r[2:] for r in sources];shapes=[r[1].shape for r in sources]
    info=[];raw=[];modelnames=[v[0] for v in packs];full=[];gold=[]
    for sid,(_,m,b,c),label in zip(ids,sources,y):
        gold.append(dict(id=sid,truth=np.where(label>0)[0].tolist(),ignored=np.where(label==0)[0].tolist(),gt=np.column_stack([b,c]).astype(int).tolist(),models=[]))
    for title,pack,expected,score in packs:
        assert sha(pack)==expected
        if title=='E21-C':
            stream=io.BytesIO()
            with zipfile.ZipFile(pack) as z, zipfile.ZipFile(stream,'w') as parsed:
                for n in z.namelist():
                    buf=z.read(n)
                    if n.endswith('.txt'):
                        lines=[line.split() for line in buf.decode('utf-8-sig').splitlines()]
                        assert [i for i,v in lines]==ids and all(v in ('1','-1') for i,v in lines)
                        buf=''.join(i+('  1\n' if v=='1' else ' -1\n') for i,v in lines).encode('utf-8')
                    parsed.writestr(n,buf)
            stream.seek(0)
            p,d,m=read_export(stream,ids,shapes)
        else:p,d,m=read_export(pack,ids,shapes)
        matrices=np.stack([confusion(a,s[1]) for a,s in zip(m,sources)])
        res=report(y,p,gt,d,matrices)
        assert all(abs(n-score[k])<1e-10 for k,n in res.items() if k in score),(title,res,score)
        for i,(label,flag,det,truth,cmm) in enumerate(zip(y,p,d,gt,matrices)):
            st=details(det,truth)
            fp=np.where((label<0)&flag)[0].tolist();fn=np.where((label>0)&~flag)[0].tolist()
            by=ious(cmm)
            st.update(classes=np.where(flag)[0].tolist(),cfp=fp,cfn=fn,err=len(fp)+len(fn),miou=float(np.nanmean(by)),iou={str(k):round(float(a),6) for k,a in enumerate(by) if np.isfinite(a)},pixelerr=int(cmm.sum()-cmm.trace()),valid=int(cmm.sum()))
            gold[i]['models'].append(st)
        k=len(info)
        res.update(show_tp=sum(r['models'][k]['tp'] for r in gold),show_fp=sum(r['models'][k]['fp'] for r in gold),show_fn=sum(r['models'][k]['fn'] for r in gold))
        info.append(dict(name=title,zip_sha256=expected,**res))
        full.append(dict(模型=title,**{u:round(res[v]*100,4) for u,v in zip(['分类F1%','检测mAP50%','检测mAP75%','分割mIoU%','三项均值%'],['F1','AP50','AP75','mIoU','mean'])},命中=res['show_tp'],误报=res['show_fp'],漏检=res['show_fn']))
        print(title,res,flush=True)
    for r in gold:
        r['deltas']=[delta(m,r['models'][0]) for m in r['models'][1:]]
        row={'图片ID':r['id'],'真值类别':names(r['truth']),'忽略类别':names(r['ignored']),'标注框数':len(r['gt'])}
        for n,m in zip(modelnames,r['models']):
            for col,key in [('分类预测','classes'),('分类误报','cfp'),('分类漏报','cfn'),('分类错误数','err'),('命中','tp'),('误报','fp'),('漏检','fn'),('严格定位命中','strict'),('全框命中50','all50'),('全框命中75','all75'),('单图mIoU%','miou'),('错分像素','pixelerr')]:
                val=m[key]
                row[n+'_'+col]=names(val) if isinstance(val,list) else round(100*val,4) if key=='miou' else val
        for n,z in zip(modelnames[1:],r['deltas']):
            for k,val in zip(['分类','检测','分割','分割变化_百分点'],z):row['相比'+n+'_'+k]=val
        raw.append(row)
    summary=[]
    for i,n in enumerate(modelnames[1:]):
        for j,k in enumerate(['分类','检测','分割']):
            col=[r['deltas'][i][j] for r in gold]
            summary.append(dict(参照=n,任务=k,改善=col.count('改善'),退步=col.count('退步'),持平或变化较小=col.count('持平')+col.count('变化较小'),有取舍=col.count('有取舍')))
    table(D/'315张逐图对比.csv',raw);table(D/'全组成绩.csv',full);table(D/'各任务变化张数.csv',summary)
    save(D/'cases.json',gold);save(D/'复核记录.json',dict(models=info,validation=sha(ROOT/'splits/validation_ids.txt'),native=obs))
    print(summary)
if __name__=='__main__':main()
