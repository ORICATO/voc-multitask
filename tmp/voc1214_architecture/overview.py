from canvasx import *
def overview(p):
    p.start(1,'01_整体模型结构图','VOC_1214 三任务模型结构图','单张图像通过一次共享骨干，同时完成多标签分类、目标检测和语义分割。','推理路径   /   94,412,659 个参数')
    stem(p)
    p.panel(48,410,462,290,BLUE,'多标签分类','F4、F5')
    p.box(65,480,428,78,['整图分支   /   F5','有效区域平均池化 → 全连接 → 20 类'],BLUE,True,fs=21)
    p.box(65,571,428,78,['局部分支   /   F4 + F5','融合特征 → 类别响应图 → LogSumExp'],BLUE,True,fs=21)
    p.center(48,673,462,'两路各输出 20 个独立类别分数',19,BLUE[0],1)
    p.panel(538,410,844,290,ORANGE,'双检测头','F2–F5')
    for x,head,s1,s2 in [(556,'主头   /   距离分布回归','4 层 · 6,885 个预测位置','四边各 17 档 → 最多 32 框'),(974,'辅助头   /   FCOS','5 层 · 27,621 个预测位置','最细步长 4 → 最多 32 框')]:
        p.box(x,480,390,108,[head,s1,s2],ORANGE,True,fs=22,sub=19)
        p.down(x+195,588,612,PURPLE[0])
    p.box(556,613,808,73,['区域精修   /   最多 64 个候选框 + F2–F5','在 24 × 24 网格上预测区域类别、质量、边界偏移和局部掩膜'],PURPLE,fs=21,sub=19)
    p.panel(1410,410,462,290,GREEN,'语义分割','F2–F5')
    p.box(1427,480,428,77,['上下文融合   /   F3–F5','对齐至 72 × 72，提取 160 通道特征'],GREEN,True,fs=21)
    p.down(1641,557,577,GREEN[0])
    p.box(1427,578,428,77,['细节解码   /   引入 F2','上采样后拼接，输出 144 × 144 × 21'],GREEN,True,fs=21)
    p.center(1410,676,462,'去除填充，恢复原图尺寸',19,GREEN[0],1)
    for x,pal in [(279,BLUE),(960,PURPLE),(1641,GREEN)]:p.down(x,700,727,pal[0])
    p.rect(48,728,1824,54,PURPLE[1],PURPLE[2],9)
    p.txt(72,755,'跨任务融合',23,PURPLE[0],1)
    p.txt(250,755,'整图与局部分数、两路候选框、区域精修结果、语义分数图共同参与最终判定。',21,INK)
    p.txt(1848,755,'融合细节见第 4 页',18,PURPLE[0],0,'r')
    for x,pal in [(329,BLUE),(960,ORANGE),(1591,GREEN)]:p.down(x,782,812,pal[0])
    outputs(p)
    p.end('验证样例 2010_001908  ·  尺寸按高 × 宽 × 通道标注，省略批次维。教师只在训练阶段使用。','Unified.forward    /    final_prediction    /    配置 D576')

def stem(p):
    p.image(48,142,224,168)
    p.right(272,226,307)
    p.box(308,142,238,168,['图像预处理','等比缩放与居中填充','归一化 + 有效区掩膜','576 × 576 × 3'],NEUTRAL,fs=23,sub=19,space=32)
    p.right(546,226,582)
    p.rect(583,142,1289,168,TEAL[1],TEAL[2],14)
    p.txt(606,169,'ConvNeXt V2-Base  共享骨干',24,TEAL[0],1)
    p.txt(1848,169,'入口步长 4，相邻阶段之间下采样 2 倍',18,TEAL[0],0,'r')
    xs=[605,923,1241,1559]
    for i,(x,level,side,ch,depth) in enumerate(zip(xs,['C2','C3','C4','C5'],[144,72,36,18],[128,256,512,1024],TRACE['depths'])):
        p.rect(x,195,290,98,BG,TEAL[2],9)
        l=[57,48,38,28][i]
        p.planes(x+41-l/2,249-l/2,l,TEAL)
        p.txt(x+94,225,f'{level}   ·   {depth} 个残差块',20,TEAL[0],1,maxw=181)
        p.txt(x+94,262,f'{side} × {side} × {ch}',21,BODY,1)
        if i<3:p.right(x+290,244,x+316,TEAL[0])
        p.down(x+145,293,329,TEAL[0])
    p.rect(48,330,1824,50,INK,r=9)
    p.txt(72,355,'共享特征',22,BG,1)
    p.txt(218,355,'各级输出分别经过 LayerNorm2d，得到 F2、F3、F4、F5',21,'#F1F8FF')
    p.txt(1848,355,'步长依次为 4、8、16、32',20,'#C6EAE9',1,'r')
    for x,pal in [(279,BLUE),(758,ORANGE),(1162,ORANGE),(1641,GREEN)]:p.down(x,380,409,pal[0])

def outputs(p):
    for x,pal,title in [(48,BLUE,'分类结果'),(668,ORANGE,'检测结果'),(1288,GREEN,'分割结果')]:
        p.rect(x,813,584,184,BG,pal[2],14,2)
        p.txt(x+21,846,title,24,pal[0],1)
    p.txt(609,846,'统一阈值 0.62',19,MUTED,0,'r')
    for i,(c,k,col) in enumerate([('狗','dog','#316BC6'),('人','person','#058663')]):
        a=float(scores[k]);y=899+55*i
        p.txt(72,y,c,22,INK,1)
        p.rect(127,y-8,367,16,PLAIN,r=6)
        p.rect(127,y-8,367*a,16,col,r=6)
        p.txt(610,y,f'{100*a:.1f}%',23,col,1,'r')
    p.txt(689,887,'规则 80% + LightGBM 20%',20)
    p.txt(689,925,'按类 NMS，IoU 阈值 0.56',20)
    p.txt(689,964,'狗 96.6%    人 82.0%    显示阈值 0.50',19,MUTED)
    X,Y,fw=1030,830,200
    p.image(X,Y,fw,150)
    for row,col in zip(TRACE['display'],['#195EF4','#00E7A8']):
        l,t,r,b,c,v=row
        p.rect(X+l*.4,Y+t*.4,(r-l)*.4,(b-t)*.4,None,col,lw=2.4)
    p.txt(1309,887,'类别先验 + 局部掩膜修正',20)
    p.txt(1309,925,'逐像素取最大值，含背景 21 类',19)
    p.txt(1309,964,'示例输出 375 × 500 索引图',19,MUTED)
    X=1650
    p.rect(X,Y,200,150,'#F0F3F7')
    # Draw label contours from the archived prediction rather than a synthetic illustration.
    import cv2
    for cat,col in [(12,'#316BC6'),(15,'#058663')]:
        contours,hier=cv2.findContours((mask==cat).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        for j,c in enumerate(contours):
            if cv2.contourArea(c)<2:continue
            fill=col if hier[0][j][3]<0 else '#F0F3F7'
            p.line([(X+float(i)*.4,Y+float(k)*.4) for i,k in c.reshape(-1,2)],None,0,False,False,fill)
