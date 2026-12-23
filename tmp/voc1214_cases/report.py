from pathlib import Path
import json
p=Path('tmp/voc1214_cases')
def read(f):return (p/f).read_text('utf-8-sig')
db=json.loads(read('records.json'))
rows={x['id']:x for x in db['rows']}
assert db['info'][0]['name']=='VOC_1214'
def extract(f):return json.JSONDecoder().raw_decode(read(f).split('const cases=')[1])[0]
notes={}
for id,k,t,z,s,m,*_ in json.loads(read('focus2.json')):
 s=s.replace('两版都','').replace('两版均','').replace('旧版在显示阈值下命中三艘船。','').replace('新版','模型').replace('模型猫的','猫的').replace('模型椅子','椅子').replace('模型人物','人物')
 notes[id]=[t.replace('新版','模型'),s,m]
for j,(id,t,s) in enumerate(extract('third.cjs')):notes[id]=[t,s,'mask' if j<6 else 'box']
for id,t,s in extract('fourth.cjs')[2:]:notes[id]=[t,s,'box']
first='2010_003174 2010_001514 2008_005214 2010_001413 2010_003127 2009_004568'.split()
groups={k:i for i,l in enumerate(['2009_001768 2010_002055 2009_005194','2010_001514 2009_004095 2008_006289 2009_004635 2008_000725 2008_003034','2008_005214 2010_001413 2010_003127 2008_006140 2008_008362 2010_003017 2009_004789 2008_004453','2010_000588 2009_002083 2008_005197 2008_006327 2008_002273 2010_002786 2009_004990','2009_004568']) for k in l.split()}
out=[]
for id in first+[x for x in notes if x not in first]:
 t,s,m=notes[id];x=rows[id];x['models']=x['models'][:1];x.pop('deltas')
 out.append(dict(**x,t=t,s=s,m=m,g=groups.get(id,5)))
assert len(out)==32
js=read('draw.js').split('function graphic')[0]
data=json.dumps(dict(names=db['names'],rows=out),ensure_ascii=False,separators=(',',':'))
assert all(v not in str(notes) for v in ['旧版','两版','E27','新版'])
html=read('report.html').replace('/*DRAW*/',js).replace('/*DB*/',data)
Path('最新模型_VOC_1214/验证集逐图对比/VOC_1214_失败案例分析.html').write_text(html,encoding='utf8')

