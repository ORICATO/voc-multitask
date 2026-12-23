"""Collate the project's existing measurement records into one offline HTML file."""
import csv, json,io,zipfile,base64,hashlib,math
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parents[2]
O=W/'outputs'
out=O/'模型优化.html'
HERE=Path(__file__).resolve().parent
S=O/'E27C_小目标检测改进'
P=O/'E27CS_中大目标与分割优化'
A=O/'combo3_ep27_512逐类分类阈值校准'
M=O/'combo3_ep27_验证集优化'
def raw(p):return p.read_text(encoding="utf-8-sig")
def obj(p):return json.loads(raw(p))
def rows(p):return list(csv.DictReader(io.StringIO(raw(p))))
def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def embedded(p,delim):
    return json.JSONDecoder().raw_decode(raw(p).split(delim,1)[1])[0]
def close(a,b):
    assert abs(float(a)-float(b))<1e-8,(a,b)
def check(a):
    for k in ('macro_f1','AP50','mIoU','mean'):assert 0<=a[k]<=1
    close(a["mean"],(a["macro_f1"]+a["AP50"]+a["mIoU"])/3)
    if a.get('integer_AP50')!=None:
        close(a['integer_mean'],(a["macro_f1"]+a["integer_AP50"]+a["mIoU"])/3)
    return a
def metrics(a):
    keys={'macro_f1':['macro_f1','Macro-F1','f1'],'AP50':['AP50','mAP50'],'mIoU':['mIoU'],'mean':['mean','综合分'],
          'AP75':['AP75','mAP75'],'integer_mean':['integer_mean','export_mean'],'integer_AP50':['integer_AP50','export_AP50']}
    d={k:float(a[v]) for k,names in keys.items() for v in names if v in a and a[v]!=''}
    return check(d)
def multi(data):return {k:metrics(v) for k,v in data.items() if isinstance(v,dict) and k in ('native','joint')}
paired=obj(O/'E21与E27_315验证逐图对照/summary.json')
e21=multi(paired["metrics"]["E21"]);e27=multi(paired["metrics"]["E27"])
e21t=multi(obj(O/'E21_原始训练权重_700测试评分/E21/scores.json')["scores"])
source=Path(r'大作业/最终交付.zip')
with zipfile.ZipFile(source) as z:
    shipped=multi(json.loads(z.read('最终交付/scores/final_metrics.json'))['INIT-KD-FULLNEW'])
m3=rows(M/'入选方案双测总表.csv')
frozen={(r['配置ID'],r['模式'],r['数据集'][:3]):r for r in m3}
def old(k,mode='联合',dataset='315'):
    a=frozen[k,mode,dataset];values=metrics(a)
    if a['导出整数框综合分']:values["integer_mean"]=float(a['导出整数框综合分'])
    return values
cal={r['方案']:metrics(r) for r in rows(A/'三组验证成绩.csv')}
a=old('shared_512');base=old('hard050')
for k in ('macro_f1','AP50','mIoU','mean'):close(cal['A'][k],a[k]);close(cal['B'][k],a[k])
for q in rows(M/'finalist_validation.csv'):
    if q['recipe'] in ['shared_512','hard050'] and q['mode']=='joint' and q['group']=='all':
        target=a if q["recipe"]=="shared_512" else base
        for k,v in metrics(q).items():
            if k in target:close(v,target[k])
            target[k]=v
c=cal['C']
small=obj(S/'复核/完整权重核验.json')
st=obj(S/'测试集700最终评分/测试集成绩.json')
ss=small['scores']['S']
c0=small['scores']['C']
for k,v in metrics(c0).items():
    if k in c:close(v,c[k])
    c[k]=v
pz=obj(P/'评估/final.json')
tables=pz['scores']
for key,partition in tables.items():
    for split,m in partition.items():check(m)
for k,v in metrics(ss).items():close(tables["S"]["validation"][k],v)
config=obj(P/'增量参数/selection.json')
assert hashfile(P/'增量参数/selection.json')==raw(P/'selection.sha256').strip()==pz['selection']
assert config['baseline_sha256']==st['checkpoint_sha256']==small['checkpoint_sha256']==hashfile(S/'E27C-S.pth')
assert pz['checkpoint']==obj(P/'E27C-Splus.sha256.json')['sha256']==hashfile(P/'E27C-Splus.pth')
assert all(hashfile(P/k)==val["sha256"] for k,val in config['screening'].items())
for k in ('development','review','train','validation'):
    assert raw(P/(k+'_ids.txt'))==raw(S/(k+'_ids.txt'))
assert set(raw(P/'train_ids.txt').split()).isdisjoint(raw(P/'validation_ids.txt').split())
assert set(raw(P/'review_ids.txt').split()).isdisjoint(raw(P/'development_ids.txt').split())
assert hashfile(A/'C.json')==hashfile(P/'C.json')==hashfile(S/'C.json')
modified=obj(A/'C.json')['classification']['thresholds']
names='飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视'.split()
assert sum(t!=.55 for t in modified)==6
history=[
 ['E21 原生','多任务基线',e21['native']],
 ['E21 联合','三个任务相互辅助',e21['joint']],
 ['E27 联合','三教师蒸馏学生',e27['joint']],
 ['E27 · 0.50','调整同类 NMS',base],
 ['共用 512','重设三项推理规则',a],
 ['E27-C','校准分类阈值',c],
 ['E27C-S','新增 P2 小目标分支',metrics(ss)],
 ['E27C-S+','中大框精修与分割',metrics(tables['S+']['validation'])]]
tests=[['E21 原生',e21t['native']],['E21 联合',e21t['joint']],['E27 · 0.50',old('hard050',dataset='700')],['共用 512',old('shared_512',dataset='700')],['E27-C',metrics(st['scores']['C'])],['E27C-S',metrics(st['scores']['S'])]]
abl={k:v['validation'] for k,v in tables.items()}
nms=O/'combo3_ep27_重复框复评'
def nms_row(split,recipe):
    return next(x for x in rows(nms/(split+'.csv')) if x["recipe"]==recipe and x["group"]=="all" and x["mode"]=="joint")
close(nms_row('validation','base')['mean'],e27["joint"]['mean'])
close(nms_row('validation','hard050')['mean'],base['mean'])
close(nms_row('test','hard050')['mean'],old('hard050',dataset='700')['mean'])
assert obj(nms/'locked_configurations.json')['checkpoint_sha256']==paired['checkpoint_sha256']['E27']
tests.insert(2,['E27 联合',metrics(nms_row('test','base'))])
xml=obj(P/'评估/XML复验.json')
close(abl['S+']['integer_mean'],xml['integer_mean'])
assert xml["weights_sha256"]==pz["checkpoint"]
def hist(head,cols):
    path=(S/"训练记录"/"p2_v2" if head=="p2" else P/"训练记录"/head)
    r=rows(path/"history.csv")
    cfg=obj(path/'train.json')
    assert len(r)==cfg['epochs']
    return [round(sum(float(t[a])*b for a,b in cols.items()),6) for t in r]
losses=[
 hist("p2",{'loss':1}),hist("roi",{'edge':1,'quality':1.5,'category':.65}),
 hist("edge",{'edge':1,'quality':2}),hist("pixel",{'ce':1,'region':.6,'aux':.25})]
assert len(losses[0])==24
agg=obj(S/'review.json')
hs=embedded(S/'小目标检测对照.html','const data=')
hp=embedded(P/'验证结果与原图对照.html','const D=')
assert hp['scores']==tables and hp['images']
pics=hp['images']
cases=hp['cases']
for z in cases:z['type']='box' if 'threshold' in z else 'seg'
for z in hs['cases']:
    if z['kind'] not in ('新增命中','仍漏检'):continue
    i=z['id'];p=hs['pics'][i];present=pics.setdefault(i,dict(split=p['split'],photo=p['image']))
    assert p['image']==present['photo']
    def det(k):
        match=next((d for d in p[k] if d[-1]==z['obj']),None)
        if not match:return None
        x,y,r,b=z["box"];l,t,m,n=match[:4]
        inter=max(0,min(r,m)-max(x,l))*max(0,min(b,n)-max(y,t))
        iou=inter/((r-x)*(b-y)+(m-l)*(n-t)-inter)
        return dict(box=match[:4],score=match[5],iou=iou,hit=True)
    cases.append(dict(id=i,kind='小目标补回' if z['kind']=='新增命中' else '小目标漏检',type='tiny',
                      label=z["c"],threshold=.5,ref=z["box"],members={k:det(k) for k in ('C','S')}))
assert sum(1 for c1 in cases if c1['kind']=='小目标补回')==7
# Only use the two original validation photographs already embedded in the prior calibration gallery.
import re
page=raw(A/'验证结果与原图对照.html')
photos={i:pic for pic,i in re.findall(r'<img src="data:image/jpeg;base64,([^"]+)" alt="验证图 ([^"]+)"',page)}
changes=rows(A/'全部判定变化.csv')
for i in ['2008_000107','2008_001610']:
    assert i in photos
    present=pics.setdefault(i,dict(split="验证",photo=photos[i]))
    assert present['photo']==photos[i]
    cases.append(dict(type="tag",id=i,label='椅子与沙发' if i=='2008_000107' else '猫与狗',kind='分类校准',changes=[a for a in changes if a['图像ID']==i]))
v=set(raw(P/'validation_ids.txt').split())
assert set(pics)<=v
assert all(base64.b64decode(v['photo'],validate=True).startswith(b'\xff\xd8') for v in pics.values())
assert len(cases)==56
payload=dict(history=history,ship=shipped,native27=e27["native"],tests=tests,extra=[[k[4:],old(k),old(k,dataset="700")] for k in ("all_544","all_576","all_608")],
                sGains={k:agg[k] for k in ['C','S','P2','L','T','up2']},sTest=st["scores"],
                tables=tables,classes=hp["classes"],photos=pics,cases=cases,thresholds=list(zip(names,modified)),loss=losses,
                sha=[paired['checkpoint_sha256']['E21'],paired['checkpoint_sha256']['E27'],small["checkpoint_sha256"],pz["checkpoint"]],
                latency=obj(P/'评估/latency.json'),ci=rows(P/'评估/配对重采样.csv'),
                cOof=cal['B_OOF'],dev_count=sum(i["count"] for i in config['screening'].values()))
payload['components']={k:t['validation'] for k,t in tables.items() if k not in ('S','S+','Loc','Balance','Lite')}
print('history',[(r[0],round(100*r[-1]["mean"],4)) for r in history])
print('case count',len(cases),'image count',len(pics),'loss end',[x[-1] for x in losses])
print('ship',shipped)
print('thresholds',[(a,b) for a,b in zip(names,modified) if b!=.55])
if (HERE/'template.html').exists():
    page=raw(HERE/'template.html')
    assert page.count('@@PAYLOAD@@')==1
    rendered=page.replace('@@PAYLOAD@@',json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    out.write_text(rendered,encoding='utf-8')
    print(out,out.stat().st_size)

