from pathlib import Path
import sys,hashlib,shutil,csv,os,concurrent.futures as cf,time
here=Path.cwd()
dest=here/'最新模型_VOC_1214'
exp=here/'outputs'
old=exp/'VOC_1214'
desk=Path(sys.argv[1])
work=here/'tmp/voc1214'
run=dest/'模型与对照'
data=dest/'复现数据'
files={}
def add(f,t):
    assert f.is_file() and t.is_relative_to(dest)
    assert t not in files
    files[t]=f
def tree(src,output):
    assert src.is_dir()
    for f in src.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.pyc','.pyo'):
            add(f,output/f.relative_to(src))
tree(old,run/'VOC_1214')
tree(desk/'VOCdataset',data/'VOCdataset')
add(desk/'VOC700训练集.zip',data/'VOC700训练集.zip')
for f in [work/'convnextv2_base_22k_224_ema.pt',here/'tmp/rtdetrv2_voc/rtdetrv2_r50vd_6x_coco_ema.pth']:
    add(f,data/'预训练权重'/f.name)
for f in ['Full/ema_30.pt','Full/regions/ema_30.pt','D3/locked_review.pth','D3/locked_review.json']:
    add(work/f,data/'阶段权重'/f)
for sub in ['D0/regions/cache_30_576','D1/regions/cache_30_576','D2/regions/cache_30_576','D576']:
    tree(work/sub,data/'折外校准'/sub)
for f in ['E27CR_训练与验证集迭代/源码/voc_kd_inputs/voc_heads/model.py','E27CR_训练与验证集迭代/实验总结.md','E27C_小目标检测改进/实验说明.md',
          'E27CS_中大目标与分割优化/实验总结.md','combo3_ep27_512逐类分类阈值校准/复现说明.md',
          'E27CR_训练与验证集迭代/评估/验证集315预测.zip','E27CR_训练与验证集迭代/测试集700最终评分/R/predictions.zip','E27CR_训练与验证集迭代/E27C-R.sha256.json']:
    add(exp/f,run/f)
for f in [*work.glob('D*.log'),*work.glob('Full*.log'),work/'locked_run.json',work/'locked_run.status.json',work/'locked_run.log',here/'tmp/voc1214_test700/infer.log']:
    if (old/'experiments/logs'/f.name).exists():continue
    if f.is_file():add(f,data/'补充日志'/f.name)
def dig(f):
    with f.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
def copy(t):
    f=files[t]
    t.parent.mkdir(exist_ok=True,parents=True)
    if not t.exists():
        with f.open('rb') as source, t.open('xb') as target:
            shutil.copyfileobj(source,target,1024*1024)
        shutil.copystat(f,t)
    a=dig(f)
    if dig(t)!=a:raise ValueError((str(t),str(f)))
    return t.relative_to(dest).as_posix(),t.stat().st_size,a
def cat(item):
    path=item.relative_to(dest).parts
    return path[0]+'/'+path[1]
print('Plan',len(files),'files, bytes',sum(f.stat().st_size for f in files.values()),'max length',max(map(lambda p:len(str(p)),files)),flush=True)
start=time.monotonic()
rows=[]
for group in sorted(set(map(cat,files))):
    with cf.ThreadPoolExecutor(5) as pool:
        result=list(pool.map(copy,[t for t in files if cat(t)==group]))
    print('SHA256 OK',group,len(result),sum(r[1] for r in result),round(time.monotonic()-start,1),flush=True)
    rows+=result
with Path(__file__).with_name('copied.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f);writer.writerow(['relative_path','bytes','sha256']);writer.writerows(rows)
print('COMPLETE',len(rows),sum(r[1] for r in rows),flush=True)
