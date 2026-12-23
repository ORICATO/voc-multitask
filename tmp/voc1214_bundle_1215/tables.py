import csv,json,hashlib
from pathlib import Path
import math
here=Path('最新模型_VOC_1214')
root=here/'模型与对照/VOC_1214'
output=here/'汇报数据'
output.mkdir(exist_ok=True)
def load(p):return json.loads((root/p).read_text('utf-8-sig'))
def read(p):
    with (root/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (output/name).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)
    print(name,len(rows)-1)
keys=['F1','AP50','AP75','mIoU','mean']
head=['分类 Macro-F1','检测 mAP50','检测 mAP75','分割 mIoU','三项均值']
def scores(r):
    vals=[float(r[k]) for k in keys]
    assert math.isclose((vals[0]+vals[1]+vals[3])/3,vals[4],abs_tol=1.e-10)
    return vals
def fmt(r):return [f'{100*x:.4f}' for x in r]
def diff(a,b):return [x-y for x,y in zip(a,b)]
def avg(rows):return [sum(c)/len(c) for c in zip(*rows)]
vals={(row['model'],row['dataset']):scores(row) for row in read('test700/comparison.csv')}
data=[['数据范围','模型或变化','单位',*head]]
for subset,name in [('validation315','正式验证 315 张'),('test700','本地测试 700 张')]:
    a=vals[('VOC_1214',subset)];b=vals[('E27C-R',subset)]
    assert a==scores(load('validation/scores.json' if subset=='validation315' else 'test700/scores.json'))
    data.extend([[name,'E27C-R','%',*fmt(b)],[name,'VOC_1214','%',*fmt(a)],[name,'新版减旧版','百分点',*fmt(diff(a,b))]])
for m in ('E27C-R','VOC_1214'):
    data.append(['测试减验证',m,'百分点',*fmt(diff(vals[m,'test700'],vals[m,'validation315']))])
write('整模型对比.csv',data)
rows=[['数据范围','模型或变化','单位',*head,'阈值0.50命中','误报','漏检']]
for group,label in [('validation','正式验证 315 张'),('review','训练集内复核 314 张')]:
    a,b=load(group+'/native/scores.json'),load(group+'/scores.json')
    for item,title in ((a,'基础三头'),(b,'完整输出')):
        rows.append([label,title,'%',*fmt(scores(item)),*[item['detection_at_0.5'][key] for key in ('TP','FP','FN')]])
    rows.append([label,'完整减基础','百分点',*fmt(diff(scores(b),scores(a))),'','',''])
write('三任务协同消融.csv',rows)
sel={r['run']:scores(r) for r in read('experiments/checkpoint_scores.csv') if r['mode']=='native' and r['checkpoint']=='fp32_e30_576'}
starts={r['run']:r for r in read('experiments/starts.csv')}
rows=[['开发折','训练数','留出数','实验编号','训练方式','单位',*head]]
for i in range(3):
    key1,key2=f'A{i}',f'D{i}'
    a,b=starts[key1],starts[key2]
    assert all(a[t]==b[t] for t in ['fit','held','full_state','train_hash','held_hash','init'])
    assert not a['teacher'] and b['teacher']
    for k,g in [(key1,'无蒸馏'),(key2,'检测特征蒸馏')]:
        rows.append([i,a['fit'],a['held'],k,g,'%',*fmt(sel[k])])
ga,gd=(avg([sel[f'{pref}{i}'] for i in range(3)]) for pref in ['A','D'])
for g,v in [('无蒸馏',ga),('检测特征蒸馏',gd)]:
    rows.append(['三折等权平均','','','',g,'%',*fmt(v)])
rows.append(['平均变化','','','','蒸馏减无蒸馏','百分点',*fmt(diff(gd,ga))])
write('蒸馏对照.csv',rows)
for f in output.glob('*.csv'):print(f.name, f.read_text('utf-8-sig').splitlines()[-3:])
