"""Plot verified model outputs and training records. Figures do not feed back into training."""
from PIL import Image,ImageDraw,ImageFont
import csv,math,os,sys
import numpy as np
from pathlib import Path
from protocol import ROOT,NAMES,load,read,sha,outer,table
from metrics import ious,match,confusion
from exports import read_export
CN='飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视'.split()
COLORS=['#2196F3','#EA5476','#A97BF4','#EC8A35','#248AB8','#18B984','#4777E7','#F05E65','#9682CE','#D68816','#DB548B','#3978DB','#4DA5D9','#F08D56','#1FC692','#C693E9','#90BB43','#DA697F','#6489D9','#D89131']
PALETTE=np.array([[0,0,0]]+[[int(c[k:k+2],16) for k in (1,3,5)] for c in COLORS])
DARK='#152E39';TEAL='#007267';FAINT='#50636F';GRID='#DFE8E9'
def font(size,bold=False):
    key='VOC_FONT_BOLD' if bold else 'VOC_FONT'
    return ImageFont.truetype(os.environ.get(key,'C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc'),size)
def put(draw,x,y,s,size=22,color=DARK,bold=False,anchor='lm'):
    draw.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
def rows(path):
    with open(path,'r',encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def linechart(draw,x,y,w,h,points,low,high,ticks,label,showband=False,fmt='.0f'):
    put(draw,x-28,y-56,label,25,DARK,True)
    axes=lambda a,b:(x+w*(a-1)/39,y+h*(high-b)/(high-low))
    for tick in ticks:
        yy=axes(1,tick)[1]
        draw.line((x,yy,x+w,yy),fill=GRID,width=2)
        put(draw,x-14,yy,format(tick,fmt),19,FAINT,False,'rm')
    for ep in (1,10,20,30,40):
        xx=axes(ep,low)[0]
        put(draw,xx,y+h+24,str(ep),19,FAINT,False,'mm')
    if showband:
        coords=[axes(q[0],q[2]) for q in points]+[axes(q[0],q[3]) for q in reversed(points)]
        draw.polygon(coords,fill='#D4EDE6')
    xx=axes(30,0)[0]
    for yy in range(y,y+h,12):draw.line((xx,yy,xx,yy+6),fill='#E08644',width=2)
    draw.line([axes(p[0],p[1]) for p in points],fill=TEAL,width=5,joint='curve')
    if showband:
        for ep,value,_,_ in points:
            cx,cy=axes(ep,value)
            draw.ellipse((cx-6,cy-6,cx+6,cy+6),fill=TEAL)
        v=next(r[1] for r in points if r[0]==30);cx,cy=axes(30,v)
        draw.ellipse((cx-8,cy-8,cx+8,cy+8),fill='#DE6527',outline='white',width=2)
        put(draw,cx,cy+(35 if cy<y+65 else -35),f'{v:.2f}%',21,DARK,True,'mm')
def curves():
    root=ROOT/'experiments'
    log=rows(root/'training/Full/loss.csv')
    data=rows(root/'checkpoint_scores.csv')
    image=Image.new('RGB',(1740,1150),'white')
    d=ImageDraw.Draw(image)
    put(d,60,62,'联合训练与内部留出表现',40,DARK,True)
    put(d,60,125,'训练损失取自全量 1,258 张训练。三项指标来自开发三折的原始任务头，阴影为各轮最低值到最高值。',24,FAINT)
    put(d,1680,62,'ConvNeXt V2-Base',24,TEAL,True,'rm')
    loss=[(int(r['epoch']),float(r['total'])) for r in log]
    linechart(d,120,255,670,300,loss,0,math.ceil(max(v for _,v in loss)),list(range(0,11,2)) if max(v for _,v in loss)>9 else list(range(0,9,2)),'联合损失')
    metrics=[]
    for j,(key,label) in enumerate([('F1','多标签分类  ·  Macro-F1'),('AP50','目标检测  ·  mAP50'),('mIoU','语义分割  ·  mIoU')]):
        pts=[]
        for ep in range(5,41,5):
            vals=[float(r[key])*100 for r in data if r['run'] in ('D0','D1','D2') and r['mode']=='native' and r['checkpoint']==f'fp32_e{ep:02d}_576']
            assert len(vals)==3
            pts.append((ep,np.mean(vals),min(vals),max(vals)))
            metrics.append(dict(metric=key,epoch=ep,average=np.mean(vals),minimum=min(vals),maximum=max(vals),D0=vals[0],D1=vals[1],D2=vals[2]))
        lo=math.floor(min(p[2] for p in pts)-1.)
        hi=math.ceil(max(p[3] for p in pts)+1.)
        step=math.ceil((hi-lo)/4);hi=lo+step*4
        x,y=[(970,255),(120,710),(970,710)][j]
        linechart(d,x,y,670,300,pts,lo,hi,range(lo,hi+1,step),label,True)
    put(d,60,1110,'横轴为训练轮次，橙色虚线标出预先选定的第 30 轮。正式验证集未用于绘制逐轮曲线。',22,FAINT)
    table(root/'fold_curves.csv',metrics)
    image.save(root/'curves.png')
def compare_box(x,m,boxes,size,gt):
    # The 255 border stays transparent. Overlays are for human inspection only.
    valid=(m>0)&(m<=20)
    a=x.astype(np.float32)
    a[valid]=.54*a[valid]+.46*PALETTE[m[valid]]
    im=Image.fromarray(a.clip(0,255).astype(np.uint8));w,h=im.size
    f=min(size[0]/w,size[1]/h)
    im=im.resize((round(w*f),round(h*f)),Image.Resampling.LANCZOS)
    dr=ImageDraw.Draw(im)
    for l,t,r,b,c,s in boxes[::-1]:
        c=int(c);l,t,r,b=[int(v*f) for v in (l,t,r,b)]
        dr.rectangle((l,t,max(r-1,l),max(b-1,t)),outline=COLORS[c],width=3)
        text=CN[c] if gt else f'{CN[c]} {s:.2f}'
        ft=font(17,True);tw=math.ceil(dr.textlength(text,font=ft))+12
        y=max(0,t-26);l=min(l,im.width-tw)
        dr.rectangle((l,y,l+tw,y+26),fill='#122630')
        put(dr,l+6,y+12,text,17,'white',True)
    return im
def examples(ids):
    path=ROOT/'validation'
    verified=read(path/'verified.json')
    assert verified['export_sha256']==sha(path/'predictions.zip')
    _,val=outer()
    desc=rows(path/'per_image.csv')
    shapes=[]
    from protocol import annotation,targets
    for i in val:shapes.append(annotation(i)[0])
    p,det,seg=read_export(path/'predictions.zip',val,shapes)
    y=targets(val)
    examples=[]
    for sid in ids:
        i=val.index(sid)
        x,m,b,c=load(sid);info=desc[i];assert info['id']==sid
        gt=np.column_stack([b,c,np.ones(len(c))]);pred=det[i][det[i][:,5]>=.5]
        pairs=match(pred,(b,c))
        img=Image.new('RGB',(1710,695),'white');draw=ImageDraw.Draw(img)
        put(draw,42,45,sid,30,DARK,True)
        put(draw,1668,45,'验证集   /   置信度 ≥ 0.50',20,TEAL,True,'rm')
        for j,(label,im) in enumerate([('输入图像',Image.fromarray(x)),('真值框与掩膜',compare_box(x,m,gt,(520,410),True)),('预测框与掩膜',compare_box(x,seg[i],pred,(520,410),False))]):
            xx=40+550*j
            put(draw,xx,105,label,22,FAINT,True)
            if j==0:
                factor=min(520/im.width,410/im.height)
                im=im.resize((round(im.width*factor),round(im.height*factor)),Image.Resampling.LANCZOS)
            draw.rectangle((xx,132,xx+530,554),fill='#F1F4F5')
            img.paste(im,(xx+(530-im.width)//2,132+(422-im.height)//2))
        one=lambda flags:'、'.join(n for n,v in zip(CN,flags) if v) or '无'
        put(draw,42,595,f'分类真值    {one(y[i]>0)}',21)
        put(draw,42,646,f'分类预测    {one(p[i])}',21)
        put(draw,1668,595,f'检测命中 {info["TP"]}    误报 {info["FP"]}    漏检 {info["FN"]}',21,DARK,True,'rm')
        put(draw,1668,646,f'单图 mIoU   {float(info["mIoU"])*100:.2f}%    有效像素错误 {info["wrong_pixels"]} / {info["valid_pixels"]}',21,FAINT,False,'rm')
        img.save(path/(sid+'.png'))
        examples.append(sid)
    (ROOT/'examples.txt').write_text('\n'.join(examples)+'\n',encoding='utf8')
if __name__=='__main__':
    if len(sys.argv)>1:examples(sys.argv[1:])
    else:curves()
