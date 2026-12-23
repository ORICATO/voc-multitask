from canvasx import *
def detection(p):
    p.start(3,'03_双检测头','双检测头如何生成候选框','主头从高层语义向下融合，再自底向上传递细节。辅助 FCOS 将检测扩展到步长 4 的特征图。','按类筛选   /   每个头最多 32 框')
    p.panel(48,142,1114,680,ORANGE,'主检测头   /   DistributionHead','2,964,824 参数')
    p.panel(1188,142,684,680,ORANGE,'辅助检测头   /   FineHead','954,558 参数')
    c=ORANGE[0]
    for x,w,l in [(70,220,'共享输入'),(333,251,'自顶向下'),(637,232,'自底向上'),(916,224,'检测特征')]:
        p.center(x,228,w,l,19,MUTED,1)
    # P6, P5, P4, P3
    for i,side in enumerate([9,18,36,72]):
        y=256+89*i
        p.box(916,y,224,64,[f'P{6-i}   ·   步长 {64//2**i}',f'{side} × {side} × 128'],ORANGE,fs=20,sub=18,space=25)
        p.right(869,y+32,915,c)
    p.box(637,256,232,64,['步长 2 卷积','P5 → P6'],ORANGE,True,fs=20,space=25)
    for i in range(3):
        y=345+89*i
        p.box(70,y,220,64,[f'F{5-i}   ·   {18*2**i} × {18*2**i}',f'1 × 1   {1024//(2**i)} → 128'],NEUTRAL,fs=20,sub=18,space=25)
        p.right(290,y+32,332,c)
        p.box(333,y,251,64,(['顶层 3 × 3 卷积','18 × 18 × 128'] if not i else ['上采样 2 倍 + 拼接','3 × 3   256 → 128']),ORANGE,True,fs=20,sub=18,space=25)
        p.right(584,y+32,636,c)
        p.box(637,y,232,64,['下采样后拼接' if i!=2 else '拼接 F2 细节','3 × 3   256 → 128'],ORANGE,True,fs=20,sub=18,space=25)
        if i<2:p.down(458,y+64,y+88,c)
        p.down(753,y,y-24,c)
    p.box(70,612,220,64,['F2   ·   144 × 144','128 通道'],NEUTRAL,fs=20,sub=18,space=25)
    p.right(290,644,332,c)
    p.box(333,612,375,64,['PixelUnshuffle 2 × 2','72 × 72 × 512 → 投影至 128 通道'],ORANGE,True,fs=20,sub=18,space=25)
    p.arr([(708,644),(753,644),(753,588)],c)
    p.txt(790,630,'各层共享分类塔与回归塔',19,INK,1)
    p.txt(790,661,'每个塔含两层 3 × 3 卷积',18,MUTED)
    p.box(70,696,1070,104,['6,885 个位置  =  72² + 36² + 18² + 9²','每个位置输出 20 个类别分数和 4 × 17 个距离分数。','每条边用 Softmax 得到概率，取 0 至 16 档的期望后乘该层步长。'],ORANGE,fs=22,sub=19,space=28)
    p.center(1208,228,644,'每层先投影到 96 通道，再将相邻高层特征上采样后相加。',19,MUTED,0,6)
    for i in range(4):
        y=256+85*i
        dim=18*(2**i)
        p.box(1209,y,174,61,[f'F{5-i}  →  96',f'{dim} × {dim}'],NEUTRAL,fs=19,sub=17,space=24)
        p.right(1383,y+30,1412,c)
        p.box(1413,y,202,61,('顶层投影' if i==0 else '上采样 2 倍 + 相加'),ORANGE,True,fs=19)
        p.right(1615,y+30,1644,c)
        p.box(1645,y,205,61,[f'P{5-i}   ·   3 × 3',f'{dim} × {dim} × 96'],ORANGE,fs=19,sub=17,space=24)
        if i<3:p.down(1514,y+61,y+84,c)
    # Fifth scale from P5, shown separately to avoid crossing the lower levels.
    p.box(1209,593,641,58,'P5 另经 3 × 3 步长 2 卷积生成 P6   ·   9 × 9 × 96',ORANGE,True,fs=19)
    p.center(1209,674,641,'P2 至 P6 共享两个卷积塔',18,MUTED)
    p.box(1209,696,641,104,['27,621 个位置  =  144² + 6,885','每点预测 20 类分数、4 个连续距离和 1 个质量分数。','四边距离经指数变换，再按尺度解码。'],ORANGE,fs=22,sub=19,space=28)
    p.down(605,822,846,c);p.down(1530,822,846,c)
    p.box(48,847,1114,67,['按类别概率取前 1,500 项   →   分数 ≥ 0.002   →   类内 NMS 0.61   →   最多 32 框'],ORANGE,True,fs=21)
    p.box(1188,847,684,67,['类别概率 × 质量概率，取前 2,200 项并开方','门槛 0.005   →   类内 NMS 0.60   →   最多 32 框'],ORANGE,True,fs=19,sub=18,space=24)
    p.down(605,914,939,PURPLE[0]);p.down(1530,914,939,PURPLE[0])
    p.box(48,940,1824,56,'合并候选  N ≤ 64    →    保留来源、类别、坐标、分数和质量    →    连同 F2–F5 一起送入区域精修模块',PURPLE,fs=22)
    p.end('两头都屏蔽填充区，并剔除原图上任一边小于 1.5 像素的框。辅助头在开方前使用等价门槛 0.000025。','dense.py    /    anchorfree.py    /    unified.py')
