import sys,json,hashlib,zipfile,xml.etree.ElementTree as ET,shutil,re,csv
from pathlib import Path
from PIL import Image
wk=Path(__file__).parent
root=Path('最新模型_VOC_1214')
dest=root/'模型结构图/答辩精简版'
doc='VOC_1214_模型架构答辩版.pptx'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
raw=json.loads((wk/'copy.json').read_text('utf-8-sig'))
short=[
['先看近处这只狗，再看左边远处的行人。这张图里有哪几类物体？它们分别在哪里？哪些像素属于它们？这三个问题分别对应多标签分类、目标检测和语义分割。',
'我们让图像只经过一次 ConvNeXt V2-Base。它提取出四级特征，浅层保留位置和轮廓，深层帮助识别类别。三个任务头共用这些特征。接下来就用远处这个人，说明小目标为什么容易漏掉。'],
['如果只看较粗的特征图，远处的行人可能只占一两个网格。针对这个问题，我们在同一套共享特征上设置了两个检测头。',
'主头负责定位。它估计当前位置到框的四条边分别有多远，每条边都有一组可能距离和概率。再按概率做加权平均，得到更细的边界位置。辅助 FCOS 则使用更细的网格，让小物体有更多机会产生候选框。两路候选合并后，交给区域模块精修。',
'在七百张测试图上，旧版命中一百九十三个小目标中的八十一个，新版命中一百零四个。这个差异反映两套完整模型的表现。'],
['狗的检测框里也包含路面。如果只看框，我们无法判断哪些像素真正属于狗。区域精修模块就从共享特征中取出候选框附近的信息，同时处理定位和轮廓。',
'沿图中的三条路径看，类别和质量帮助我们评估框是否可信，边界偏移量修正框的位置，局部掩膜补充分割轮廓。框内的语义信息还能参与检测排序，检测和分割结果也会影响整图分类。',
'在三百一十五张验证图上，基础三头的三项均值为百分之八十八点八七。加上补充分支和融合规则后，达到百分之八十九点九一。'],
['训练时，我们用 RT-DETRv2-L 做检测教师。教师使用 COCO 预训练权重，没有在课程数据上微调，整个过程保持冻结。',
'我们把同一张增强图交给教师和学生，比较三个尺度上的空间响应。学生一边跟随教师学习目标的位置，一边用真实标注学习三个任务。',
'在训练集内部的三折对照中，学生基础三头的检测 mAP50 从百分之八十三点七一提高到百分之八十四点七一。部署时移除教师和投影层，仍然只运行一个学生模型。']]
entries=['点出近处的狗和左边的行人。','先指上方的主头，再指下方的辅助头。','沿三条分支分别指向评分、位置和轮廓。','沿虚线指出冻结教师，最后回到学生模型。']
md=['# VOC_1214 模型架构讲稿','[打开四页可编辑演示稿]('+doc+')　[四张 4K 结构图](高清结构图)　[原版分层详图](../读图说明.md)',
'这四页可以直接接在已有答辩的模型架构部分。按小组分配的时间选一栏排练，时间点为本部分开始后的累计时长。','''| 页码 | 讲解重点 | 5 分钟 | 6 分钟 | 8 分钟 |
|---|---|---|---|---|
| 1 | 一次提取特征，三项输出 | 0:00–0:50 | 0:00–1:00 | 0:00–1:30 |
| 2 | 双检测头如何分工 | 0:50–2:15 | 1:00–2:40 | 1:30–3:40 |
| 3 | 区域精修与三任务协同 | 2:15–3:40 | 2:40–4:20 | 3:40–5:50 |
| 4 | 教师如何指导学生 | 3:40–5:00 | 4:20–6:00 | 5:50–8:00 |''',
'**5 分钟**用下面的短稿。**6 分钟**用 PPT 的备注或下面的常规讲稿。**8 分钟**在常规讲稿基础上，每页再加一个例子并留出指图时间。时间为排练建议，讲两版稿中的一版即可。']
assert not (dest/doc).exists()
candidate=wk/'export/slides.pptx'
assert sha(candidate)==json.loads((wk/'qa/receipt.json').read_text('utf-8-sig'))['finalSha256']
shutil.copyfile(candidate,dest/doc)
with zipfile.ZipFile(dest/doc) as z:
    assert z.testzip() is None
    for i,r in enumerate(raw,1):
        pg=ET.fromstring(z.read(f'ppt/slides/slide{i}.xml'))
        content=''.join(k.text or '' for k in pg.findall('.//{*}t'))
        assert r['title'] in content and r['subtitle'] in content and len(pg.findall('.//{*}cxnSp'))>=5
        ns=ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{i}.xml'))
        body=next(x for x in ns.findall('.//{*}sp') if x.find('.//{*}ph') is not None and x.find('.//{*}ph').attrib.get('type')=='body')
        paragraphs=body.findall('.//{*}p')
        def val(par):return ''.join(t.text or '' for t in par.findall('.//{*}t'))
        a=[val(p) for p in paragraphs]
        assert all(w in ''.join(a) for w in [*r['cues'],*r['sources'],r['extra'],r['duration']])
        for h in ('Notes','Sources'):
            assert paragraphs[a.index(h)].find('.//{*}rPr').attrib.get('b') in ('true','1')
        assert a[a.index('Sources')-2:a.index('Sources')]==['','']
        assert len(body.findall('.//{*}buChar'))==len(r['cues'])+2+len(r['sources'])
        img=wk/'qa'/f'print{i}.png'
        with Image.open(img) as im:assert im.size==(3840,2160);im.verify()
        filename=f"高清结构图/{i:02d}_{r['label']}.png"
        shutil.copyfile(img,dest/filename)
        md.extend([f"## {i}　{r['title']}",f"[查看本页结构图]({filename})　{entries[i-1]}",'### 5 分钟短稿',*short[i-1],'### 6 分钟常规讲稿',*r['cues'],'### 8 分钟版可补充',r['extra']])
        print(i,filename,'native notes, points, titles OK')
md.extend(['## 备查数据','第二页是新旧完整模型在 700 张测试图上的本地对照。小目标以图像长边折算到 512 像素后面积小于 32² 为准，统计所有导出框，IoU 至少 0.50。第一页用的是验证图片，不能把其中的行人计入第二页的 193 个测试目标。','第三页对比同一模型的基础三头与完整输出，三项均值为分类 Macro-F1、检测 mAP50、分割 mIoU 的等权平均。第四页固定第 30 轮、相同初始权重和输入尺寸，只比较基础三头。','[小目标命中数](../../模型与对照/VOC_1214/test700/box_coverage.csv)　[协同消融](../../汇报数据/三任务协同消融.csv)　[蒸馏对照](../../汇报数据/蒸馏对照.csv)'])
text='\n\n'.join(md)+'\n'
assert all((dest/k).exists() for k in re.findall(r'\]\(([^)]+)\)',text))
(dest/'5至8分钟讲稿.md').write_text(text,'utf8')
print('counts',[sum(map(len,a)) for a in short],[sum(map(len,r['cues'])) for r in raw])
