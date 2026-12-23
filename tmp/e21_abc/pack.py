from pathlib import Path
import zipfile,hashlib,ast,json,sys
root=Path('outputs/E21_三组迁移实验')
out=Path('tmp/e21_abc')/'release'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(n):return json.loads((root/n).read_text(encoding="utf-8-sig"))
main=[p for p in (root/'源码').rglob('*') if p.is_file() and p.suffix in ('.py','.txt','.html')]
for f in main:
 if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8-sig'))
main+=[root/k for k in ['迁移参数.json','本机单图推理.ps1','实验设计.md','使用与复现.md']]+list(root.glob('*_ids.txt'))
lock=get("方案锁定.json")
for n,h in lock["files"].items():assert sha(root/n)==h,n
for n,h in lock["source_hashes"].items():assert sha(root/n)==h,n
assert sha(root/"方案锁定.json")==(root/"方案锁定.sha256").read_text(encoding='ascii').strip()
supp=[root/k for k in ("方案锁定.json","方案锁定.sha256","三组实验成绩.csv","实验结果.md")]
supp += [root/n for n in lock['files'] if root/n not in main and (root/n).suffix!='.pth']
supp += [p for p in (root/"评估").glob("*") if p.suffix in ('.csv','.json')]
supp += [root/"开发/AB/by_class.csv",root/"开发集基线.csv"]
paths=[]
for title,items in [('源码复现包',main),('增量与实验记录',main+supp+[root/'E21-ABC-增量.pth']),('完整推理包',main+supp+[root/'E21-ABC.pth',root/'E21-ABC-增量.pth'])]:
 path=root/f"E21-ABC_{title}.zip"
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  assert len(items)==len(set(items))
  for f in sorted(items):
   assert f.is_file() and f.suffix not in ('.png','.jpg','.npz','.pyc','.npy')
   z.write(f,f.relative_to(root).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.pth' else zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  assert sum(n.endswith('.pth') for n in z.namelist())=={'源码复现包':0,'增量与实验记录':1,'完整推理包':2}[title]
  dst=out/title
  z.extractall(dst)
  for f in items:assert sha(dst/f.relative_to(root))==sha(f)
 print(title,len(items),path.stat().st_size,flush=True)
 paths.append(path)
files=sorted(paths+[root/v for v in ['E21三组迁移实验.html','E21-ABC.pth','E21-ABC-增量.pth','使用与复现.md','实验结果.md','三组实验成绩.csv','方案锁定.json','评估/配对重采样.csv','评估/交付核验.json','评估/验证集导出核验.json','评估/scores.json']]+list((root/'验证集预测').glob('*.zip')))
with (root/'交付校验.sha256').open('w',encoding='utf-8') as f:
 for s in files:print(sha(s),s.relative_to(root).as_posix(),sep='  ',file=f)
print('Delivery hashes',len(files))
