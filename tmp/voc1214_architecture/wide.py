import canvasx as lib
lib.H=2120
from canvasx import *
from overview import stem,outputs
p=Doc.__new__(Doc)
p.c=canvas.Canvas(str(T/'poster.pdf'),pagesize=(W,H))
p.idx=0
p.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>VOC_1214 三任务模型全景图</title>']
p.rect(0,0,W,H,BG)
p.rect(48,33,8,50,TEAL[0],r=3)
p.txt(76,55,'VOC_1214  三任务模型全景图',43,INK,1)
p.txt(76,105,'ConvNeXt V2-Base   /   一次骨干前向   /   94,412,659 个参数   /   特征尺寸为高 × 宽 × 通道',22,MUTED)
p.right(1394,58,1457,TEAL[0]);p.txt(1475,58,'推理路径',21,TEAL[0],1)
p.right(1626,58,1689,ROSE[0],True);p.txt(1708,58,'训练监督',21,ROSE[0],1)
p.txt(1872,104,'验证样例   2010_001908',20,MUTED,0,'r')
stem(p)
# Classification paths.
p.panel(48,410,462,495,BLUE,'多标签分类头','F4、F5')
for i,(inp,mid,last) in enumerate([
    (['整图分支','F5'],['有效区加权池化','1024 维特征','LayerNorm','Dropout 0.18'],['全连接层','1024 → 20']),
    (['局部分支','F4 + F5'],['两路各自投影','对齐至 36 × 36','拼接 320 通道','卷积 → 192 通道'],['局部响应图','36 × 36 × 20'])]):
    x=66+221*i
    p.box(x,485,205,76,inp,BLUE,fs=22,sub=20)
    p.down(x+103,561,585,BLUE[0])
    p.box(x,586,205,141,mid,BLUE,True,fs=20,sub=19,space=30)
    p.down(x+103,727,751,BLUE[0])
    p.box(x,752,205,71,last,BLUE,fs=20,sub=19)
    p.down(x+103,823,848,BLUE[0])
    p.center(x,870,205,['Sigmoid','LogSumExp → σ'][i],19,BLUE[0],1,4)
# Detection paths.
p.panel(538,410,844,495,ORANGE,'双检测头','F2–F5')
for i,(top,mid,pred,choice) in enumerate([
    (['主头   /   距离分布回归','F3–F5 投影至 128 通道'],['双向特征金字塔','自顶向下上采样与拼接','引入 F2 细节，再自底向上融合','P3–P6，步长 8 / 16 / 32 / 64'],['6,885 个位置','每点 20 类分数 + 四边各 17 档'], '取距离期望，NMS 0.61'),
    (['辅助头   /   FCOS','F2–F5 投影至 96 通道'],['高分辨率特征金字塔','逐层上采样后与浅层特征相加','P5 另经步长 2 卷积得到 P6','P2–P6，步长 4 至 64'],['27,621 个位置','每点 20 类分数 + 4 个距离 + 质量'],'按类别和质量筛选，NMS 0.60')]):
    x=556+418*i
    p.box(x,485,390,76,top,ORANGE,fs=22,sub=19)
    p.down(x+195,561,585,ORANGE[0])
    p.box(x,586,390,141,mid,ORANGE,True,fs=21,sub=19,space=30)
    p.down(x+195,727,751,ORANGE[0])
    p.box(x,752,390,71,pred,ORANGE,fs=21,sub=19)
    p.down(x+195,823,848,ORANGE[0])
    p.center(x,870,390,choice,20,ORANGE[0],1)
# Segmentation path.
p.panel(1410,410,462,495,GREEN,'语义分割头','F2–F5')
p.box(1427,485,428,76,['深层上下文   /   F3、F4、F5','1 × 1 投影至 96、160、192 通道'],GREEN,fs=21,sub=19)
p.down(1641,561,585,GREEN[0])
p.box(1427,586,428,93,['上采样，对齐后拼接','72 × 72 × 448 → 192 → 160 通道'],GREEN,True,fs=21,sub=19)
p.down(1534,679,704,GREEN[0])
p.down(1751,679,704,ROSE[0],True)
p.box(1427,705,208,115,['精细解码','与 F2 投影拼接','208 → 112 → 96'],GREEN,True,fs=21,space=30)
p.box(1649,705,206,115,['粗分割监督','72 × 72 × 21','仅训练使用'],ROSE,True,fs=21,space=30,dash=True)
p.down(1534,820,845,GREEN[0])
p.center(1427,870,428,'精细分数图   144 × 144 × 21',20,GREEN[0],1)
# Readouts and ROI
for x,col in [(279,BLUE),(751,ORANGE),(1169,ORANGE),(1641,GREEN)]:p.down(x,905,937,col[0])
p.box(48,938,462,87,['整图响应 G  与  局部响应 L','各含 20 个独立类别分数'],BLUE,fs=22,sub=20)
p.box(538,938,844,87,['候选框合并   /   每个头最多 32 框，合计 N ≤ 64','保留原图坐标和类别。主头和辅助头的同类最高分分别记作 D 和 A。'],ORANGE,fs=22,sub=19)
p.box(1410,938,462,87,['恢复原图尺寸，得到分数图 Z','去填充后插值，逐像素计算类别概率'],GREEN,fs=22,sub=19)
p.down(279,1025,1057,BLUE[0]);p.down(960,1025,1057,PURPLE[0]);p.down(1641,1025,1057,GREEN[0])
p.box(48,1058,462,166,['类别信息如何复用','整图和局部分类响应进入图像分类。','两者还共同参与候选框评分。','局部响应为分割提供类别依据。'],BLUE,True,fs=22,sub=19,space=33)
p.box(1410,1058,462,166,['从分割图提取两类证据','按类统计整图概率强度 S。','在候选框内采样 11 × 11 个点，','计算属于该框类别的平均概率。'],GREEN,True,fs=22,sub=19,space=33)
p.box(538,1058,844,89,['区域精修   /   N 个候选框与 F2–F5 共同输入','框外扩至 1.8 倍，采样 24 × 24 网格。208 通道加坐标后，卷积压至 64 通道。'],PURPLE,fs=22,sub=19)
for i,l in enumerate(['区域类别 · 21 类','定位质量 · 4 维','偏移量 · 四条边','局部掩膜 · 24²']):
    x=538+i*213
    p.down(x+102,1147,1171,PURPLE[0])
    p.box(x,1172,205,52,l,PURPLE,True,fs=19,r=9)
for x,col in [(279,BLUE),(640,PURPLE),(853,PURPLE),(1066,PURPLE),(1279,PURPLE),(1641,GREEN)]:p.down(x,1224,1254,col[0])
p.rect(48,1255,1824,56,INK,r=10)
p.txt(72,1283,'跨任务融合',23,BG,1)
p.txt(256,1283,'分类使用两路候选的原始分数。检测读取分类和语义证据，分割再结合类别分数、精修后的框分数和局部掩膜。',21,'#F1F8FF')
for x,col in [(340,BLUE),(960,ORANGE),(1580,GREEN)]:
    p.down(x,1311,1342,col[0])
    p.down(x,1498,1529,col[0])
p.box(48,1343,584,155,['分类   /   五路加权','p = 0.17 G + 0.42 L + 0.23 D + 0.10 A + 0.08 S','逐类比较 p 与阈值，可同时命中多个类别。'],BLUE,fs=24,sub=20,space=40)
p.box(668,1343,584,155,['检测   /   位置修正与候选排序','按区域质量修正四边，基础修正系数为 0.45。','35 个候选特征输入 80 棵树的 LightGBM。','降权重叠框，导出最低分为 0.002。'],ORANGE,fs=23,sub=19,space=32)
p.box(1288,1343,584,155,['分割   /   前景分数更新','Z − 0.6 + 4.5 E − 8 (1 − R)²','E 为局部前景证据，R 为全局类别可靠度。','背景通道保持原分数。'],GREEN,fs=23,sub=19,space=32)
# Reuse the same sample outputs with a vertical offset.
p.c.saveState();p.c.translate(0,-717);p.svg.append('<g transform="translate(0 717)">')
a=len(lib.checktxt)
outputs(p)
for j in range(a,len(lib.checktxt)):
    i,x,y,w,s,t=lib.checktxt[j];lib.checktxt[j]=(i,x,y+717,w,s,t)
p.c.restoreState();p.svg.append('</g>')
# Training inset.
p.rect(48,1755,1824,295,ROSE[1],ROSE[2],16,2,True)
p.cap(72,1790,'仅训练使用   /   检测特征蒸馏',ROSE,24)
p.txt(1848,1790,'教师参数固定，学生和投影层接收梯度',20,ROSE[0],1,'r')
p.box(72,1837,239,144,['同一增强图像','师生共享几何变换','教师输入还原到 [0, 1]'],NEUTRAL,True,fs=22,sub=18,space=34)
p.arr([(311,1909),(337,1909),(337,1860),(361,1860)],ROSE[0],dash=True)
p.arr([(311,1909),(337,1909),(337,1957),(361,1957)],ROSE[0],dash=True)
p.box(362,1822,491,76,['冻结的 RT-DETRv2-L','COCO 预训练的 R50vd + HybridEncoder'],ROSE,True,fs=21)
p.box(362,1919,491,76,['学生主检测头 P3、P4、P5','每层 1 × 1 投影，128 → 256 通道'],TEAL,True,fs=21)
for y in [1860,1957]:p.right(853,y,895,ROSE[0],True)
p.box(896,1822,471,173,['有效区域内的空间相关性损失','步长 8、16、32 的损失权重','分别为 0.40、0.35、0.25','前 3 轮逐渐增加蒸馏强度'],ROSE,True,fs=21,space=33)
p.right(1367,1909,1407,ROSE[0],True)
p.box(1408,1822,440,173,['联合训练 40 轮','取第 30 轮 EMA 并冻结基础模型','再训练辅助 FCOS 和区域模块 30 轮','部署时移除教师和投影层'],TEAL,True,fs=21,space=33)
p.center(72,2021,1776,'第一阶段总损失 = 4 × 分类损失 + 0.45 × 检测损失 + 1.8 × 分割损失 + λ × 蒸馏损失',20,ROSE[0],1)
p.txt(48,2086,'示例中的两种颜色对应狗和人。图中位置数按 576 × 576 输入计算，批次维已省略。',19,MUTED)
p.txt(1872,2086,'VOC_1214    /    D576    /    FP32',19,TEAL[0],1,'r')
p.c.showPage()
p.svg.append('</svg>')
(sf/'00_训练与推理全景图.svg').write_text('\n'.join(p.svg),encoding='utf8')
p.save()
