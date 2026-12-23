from cases import *
import re
dest=D/'新增难例'
cases=read(T/'check2/cases.json')
by={r['id']:r for r in cases}; data=read(T/'focus2.json')
raw={r['id']:r for r in read(T/'records.json')['rows']}
assert len(set(d[0] for d in data))==18 and not set(d[0] for d in data)&set(r[0] for r in read(T/'focus.json'))
assert min(cases,key=lambda r:r['models'][0]['miou'])['id']=='2010_002379'
def decode(x,shape):
 a=np.frombuffer(base64.b64decode(x),dtype='<u4')
 return np.repeat((a>>24).astype(np.uint8),a&0xffffff).reshape(shape)
bags=[zipfile.ZipFile(ROOT/'validation/predictions.zip'),zipfile.ZipFile(ROOT.parent/'E27CR_训练与验证集迭代/评估/验证集315预测.zip')]
lines=[];per_obj=[]; details=[]
for j,(sid,kind,title,zoom,sub,mode,region) in enumerate(data,1):
 r=by[sid];a,b=r['models'][:2]
 paths1=list((dest/'对照图').glob(f'{j:02}_*_{sid}.png'));assert len(paths1)==1
 link=paths1[0].relative_to(dest).as_posix()
 with Image.open(paths1[0]) as im:assert im.size==(1920,1080);im.verify()
 im,_,gtpath=paths(sid)
 assert im.read_bytes()==base64.b64decode(raw[sid]['img'])
 with Image.open(gtpath) as im:truth=np.array(im)
 assert np.array_equal(decode(raw[sid]['gtmask'],truth.shape),truth)
 errors=[]
 for ix,z in enumerate(bags):
  row=dict(raw[sid]['models'][ix])
  with Image.open(io.BytesIO(z.read('predictions/segmentation/'+sid+'.png'))) as im:pred=np.array(im)
  assert np.array_equal(decode(row.pop('mask'),truth.shape),pred) and row==r['models'][ix]
  cm=confusion(pred,truth);np.fill_diagonal(cm,0)
  t,q=divmod(cm.argmax(),21)
  label=['背景']+CN
  errors.append((label[t],label[q],int(cm[t,q])))
 for i,obj in enumerate(r['gt']):
  qa=a['best'][i];qb=b['best'][i]
  per_obj.append({'图片ID':sid,'真值编号':i+1,'类别':CN[obj[4]],'标注框_VOC闭区间':str([obj[0]+1,obj[1]+1,*obj[2:]]),
     'E27C-R匹配框得分':qb['conf'],'VOC_1214匹配框得分':qa['conf'],'新版展示框最佳同类IoU':qa['iou'],'新版全部框最佳同类IoU':qa['potential'],
     '新版状态':'命中' if i not in a['miss'] else '低分匹配' if qa['conf']!=None else '未匹配'})
 details.append({'图片ID':sid,'主要现象':kind,'讲解重点':title,'证据':sub,'分类真值':names(r['truth']),'分类忽略':names(r['ignored']),'GT':len(r['gt']),
    **{f'{n}_{key}':val for n,obj in [('E27C-R',b),('VOC_1214',a)] for key,val in [
    ('分类',names(obj['classes'])),('错报类别',names(obj['cfp'])),('漏报类别',names(obj['cfn'])),('命中',obj['tp']),('误报',obj['fp']),('漏检',obj['fn']),('全量框命中',obj['all50']),('单图mIoU%',round(100*obj['miou'],4)),('错分像素',obj['pixelerr'])]},
    '新版主要错分真值':errors[0][0],'新版主要错分预测':errors[0][1],'主要错分像素数':errors[0][2],'有效像素':a['valid'],'对照图':link})
 lines.append(f'| [{sid}]({link}) | {kind} | {title} | {a["tp"]}/{len(r["gt"])} | {a["all50"]}/{len(r["gt"])} | {100*b["miou"]:.2f}% | {100*a["miou"]:.2f}% |')
table(dest/'18张难例指标.csv',details);table(dest/'逐目标匹配.csv',per_obj)
text="""# VOC_1214 验证集新增难例

这 18 张图均取自固定的 315 张验证集，未与上一批对照图重复。参照模型为 E27C-R。按错误类型选例，既包括相对旧版退步的情况，也包括两版都难以处理、或某项改善而另一项仍有不足的图片。不能据此估计错误率。

[全部对照图](对照图)　[逐图数据](18张难例指标.csv)　[每个真值目标的匹配情况](逐目标匹配.csv)　[打开原 315 张浏览器，按 ID 搜索](../315张逐图浏览.html)

## 答辩最值得讲的三张

### 1. 类别混淆　2010_000588

![客厅里的椅子和沙发](对照图/01_类别混淆_2010_000588.png)

左边和中间的两把椅子在课程标注里都属于椅子。新版在对应位置给出了两个沙发框，分数为 0.744 和 0.634，而且把 13,310 个椅子像素分给了沙发。查看全部候选后能找到正确的椅子框，分数只有 0.303 和 0.058。这个例子说明模型找到了物体所在的区域，类别和排序仍有问题。

### 2. 高分框的定位偏差　2009_004095

![障碍物后的行人](对照图/03_定位偏差_2009_004095.png)

人物被障碍物部分遮挡。分数 0.901 的人物框只框到上半身，与真值框的 IoU 为 0.457，低于 0.50。低分候选中还有一个 IoU 为 0.653 的正确框，但分数只有 0.154。单图分割 mIoU 达到了 99.68%。分割忽略标注不确定区域，检测要求框与整个标注范围重叠，两项分数衡量的内容不同。

### 3. 分类和框正确，分割仍大面积漏分　2010_002379

![近景花朵与盆栽](对照图/04_分割漏分_2010_002379.png)

课程标注将花和大面积叶片都划入盆栽。模型判出了盆栽，框的 IoU 约为 0.698，但分割主要覆盖花朵，102,954 个盆栽像素被判成背景。单图 mIoU 从旧版的 27.99% 降至 15.73%，是本次 315 张中最低的一张。

## 全部 18 张

点击图片编号查看四栏对照和局部细节。若要讨论小目标，优先使用 2010_002055、2008_005214、2008_006140。如果需要解释为什么单图分数有时会误导，可用 2008_006327 的额外猫类像素或 2009_001768 的手臂。

| 图片编号 | 主要现象 | 观察点 | 新版显示命中 | 新版全部框命中 | 旧版单图 mIoU | 新版单图 mIoU |
|---|---|---|---:|---:|---:|---:|
""" + '\n'.join(lines)+"""

## 避免误读

- 展示框要求得分至少 0.50，同图同类逐分数降序选择尚未占用且 IoU 至少 0.50 的真值。全部框命中统计所有已导出的候选。两列分母均为本图真值框数，二者的差表示有低分匹配但未显示。全量框仍未匹配时，可能是缺少同类候选、边界偏差或多个目标竞争同一候选。仅凭导出结果不能推断过滤之前的网络输出。
- 整图分类与目标检测独立计分。VOC_1214 的分类阈值为 0.62，分类困难项不计入错误。单图 mIoU 对本图真值或预测中出现的类别求均值，包含背景，忽略标记 255。多预测一个不存在的类别就会引入零 IoU 项。单图均值不代替全验证集按累计混淆矩阵计算的成绩。
- 以课程标注为准。图 06 中的鸟形摆件、图 16 中未栽种植物的容器容易引起歧义。它们没有对应类别的真值框，应表述为相对标注的误报。
- 黄框指出下方局部对照的位置。放大的框图用青色实线表示标注或正确预测，红色虚线表示误报。掩膜对照不画检测框。所有预测均来自已锁定的模型，本次仅复算验证数据并选图，没有重新训练或调整阈值。
"""
assert all((dest/k).exists() for k in re.findall(r'\]\(([^)]+)\)',text))
(dest/'新增难例分析.md').write_text(text,encoding='utf8')
print('OK',len(details),len(per_obj),len(lines))
print('low for all',min((r['models'][0]['miou'],r['id']) for r in cases))
print([o for o in per_obj if o['图片ID']=='2009_004095'])
