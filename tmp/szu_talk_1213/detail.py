from pathlib import Path
import csv,os,json
r=Path(os.environ['REXP'])
def rd(f): return list(csv.DictReader(f.open(encoding='utf-8-sig')))
A=rd(r.parent/'E21_三组迁移实验/三组实验成绩.csv')
j=json.load(open("evidence.json",encoding='utf-8'));j['stages']={x["组"]:x for x in A if x['范围']=='validation'}
j['dense']=rd(r/'训练记录/dense/history.csv')
json.dump(j,open('evidence.json','w',encoding='utf-8'),ensure_ascii=False)
print([(x['recipe'],*[round(float(x[k])*100,4) for k in ['AP50','AP75','mIoU','mean']]) for x in j['models']])
print('max improvement',(float(j['stages']['V_R']['综合分'])-float(j['stages']['J']['综合分'])))
print([x['epoch'] for x in j['base'] if float(x['mean'])==max(float(x['mean']) for x in j['base'])])
