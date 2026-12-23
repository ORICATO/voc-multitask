"""Vector publication primitives. One set of geometry emits both SVG and PDF."""
import math, json,io,sys,zipfile,base64,csv,os,html
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
import numpy as np
from PIL import Image
T=Path(__file__).parent
root=Path('最新模型_VOC_1214')
src=root/'模型与对照/VOC_1214'
fig=root/'模型结构图'
sf=fig/'SVG'
sf.mkdir(exist_ok=True)
W,H=1920,1080
for tag,name in [('R','msyh'),('B','msyhbd')]:
    pdfmetrics.registerFont(TTFont(tag,'C:/Windows/Fonts/'+name+'.ttc',subfontIndex=0))
INK='#102D41';BODY='#203F54';MUTED='#50677B';WIRE='#536F85';EDGE='#C8D6E0';PLAIN='#F4F7FA';BG='#FFFFFF'
TEAL=('#006A70','#E4F4F3','#A4D8D4')
BLUE=('#2457AB','#ECF3FF','#B7D0F9')
ORANGE=('#A44B0D','#FFF2E5','#F1C392')
GREEN=('#006F50','#E6F6EE','#A0D9BF')
PURPLE=('#6540A7','#F1EDFE','#C9BCED')
ROSE=('#9B375E','#FEEFF3','#EFBAD0')
NEUTRAL=(INK,'#EFF4F8',EDGE)
DARK=('#FFFFFF',INK,INK)
TRACE=json.loads((T/'gpu.json').read_text('utf8'))
sid=TRACE['sample']
photo=(root/'复现数据/VOCdataset/trainval/trainval_images'/(sid+'.jpg')).read_bytes()
with zipfile.ZipFile(src/'validation/predictions.zip') as z:
    mask=np.array(Image.open(io.BytesIO(z.read('predictions/segmentation/'+sid+'.png'))))
with (src/'validation/class_probabilities.csv').open(encoding='utf-8-sig') as f:
    scores=next(r for r in csv.DictReader(f) if r['id']==sid)
checktxt=[];warnings=[];annotations=[]
def he(x): return html.escape(str(x),quote=True)
def color(c):return HexColor(c)
def fmt(x):return f'{x:.2f}'.rstrip('0').rstrip('.')
def rgb(x):return tuple(bytes.fromhex(x[1:]))
class Doc:
    def __init__(self):
        self.c=canvas.Canvas(str(fig/'VOC_1214_整体模型结构图.pdf'),pagesize=(W,H),pageCompression=1)
        self.c.setTitle('VOC_1214 三任务模型结构图')
        self.c.setAuthor('VOC_1214')
    def start(self,num,name,title,subtitle,trail):
        self.idx=num;self.name=name
        self.c.bookmarkPage(str(num))
        self.c.addOutlineEntry(title,str(num),0,False)
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>{he(title)}</title><desc>{he(subtitle)}</desc>']
        self.rect(0,0,W,H,'#FFFFFF')
        self.rect(48,38,7,48,TEAL[0],r=3)
        self.txt(76,57,title,40,INK,1,maxw=1220)
        self.txt(77,104,subtitle,21,MUTED,maxw=1480)
        self.txt(1872,50,'VOC_1214    /    '+str(num).zfill(2)+'   —   05',22,TEAL[0],1,'r')
        self.txt(1872,93,trail,19,MUTED,0,'r',maxw=330)
    def end(self,foot,foot2):
        self.line([(48,1024),(1872,1024)],EDGE,1.8)
        self.txt(48,1051,foot,18,MUTED,maxw=1200)
        self.txt(1872,1051,foot2,17,MUTED,0,'r',maxw=596)
        self.c.showPage()
        self.svg.append('</svg>')
        (sf/(self.name+'.svg')).write_text('\n'.join(self.svg),encoding='utf8')
    def paint(self,fill,stroke,lw,dash):
        c=self.c;c.setLineWidth(lw);c.setDash([8,6] if dash else []);c.setLineJoin(1);c.setLineCap(1)
        if fill:c.setFillColor(color(fill))
        if stroke:c.setStrokeColor(color(stroke))
        return f' fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{lw}" stroke-linejoin="round" stroke-linecap="round"'+(' stroke-dasharray="8 6"' if dash else '')
    def rect(self,x,y,w,h,fill=BG,stroke=None,r=0,lw=1.6,dash=False):
        style=self.paint(fill,stroke,lw,dash)
        self.c.roundRect(x,H-y-h,w,h,r,fill=int(bool(fill)),stroke=int(bool(stroke)))
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"{style}/>')
    def dot(self,x,y,r=4,fill=WIRE,stroke=None,lw=1.8):
        style=self.paint(fill,stroke,lw,False)
        self.c.circle(x,H-y,r,fill=int(bool(fill)),stroke=int(bool(stroke)))
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}"{style}/>')
    def line(self,pts,col=WIRE,lw=2.5,dash=False,arrow=False,fill=None):
        style=self.paint(fill,col,lw,dash)
        path=self.c.beginPath();path.moveTo(pts[0][0],H-pts[0][1])
        for x,y in pts[1:]:path.lineTo(x,H-y)
        if fill:path.close()
        self.c.drawPath(path,stroke=int(bool(col)),fill=int(bool(fill)))
        points=' '.join(fmt(x)+','+fmt(y) for x,y in pts)
        tag='polygon' if fill else 'polyline'
        self.svg.append(f'<{tag} points="{points}"{style}/>')
        if arrow:
            x,y=pts[-1];x0,y0=pts[-2];L=math.hypot(x-x0,y-y0);assert L>=9,(self.idx,pts)
            ux=(x-x0)/L;uy=(y-y0)/L;size=10+max(0,lw-2)*1.25
            self.line([(x,y),(x-ux*size-uy*size*.48,y-uy*size+ux*size*.48),(x-ux*size+uy*size*.48,y-uy*size-ux*size*.48)],col,1,False,False,col)
    def arr(self,pts,col=WIRE,lw=2.6,dash=False):self.line(pts,col,lw,dash,True)
    def down(self,x,y,z,col=WIRE,dash=False):self.arr([(x,y),(x,z)],col,dash=dash)
    def right(self,x,y,z,col=WIRE,dash=False):self.arr([(x,y),(z,y)],col,dash=dash)
    def txt(self,x,y,s,size=21,col=BODY,bold=0,anchor='l',maxw=None):
        f='B' if bold else 'R'
        s=str(s)
        wid=pdfmetrics.stringWidth(s,f,size)
        if maxw and wid>maxw:
            size=round(size*maxw/wid,2)
            wid=pdfmetrics.stringWidth(s,f,size)
        if size<16.6:warnings.append((self.idx,s,round(size,1)))
        left={'l':x,'c':x-wid/2,'r':x-wid}[anchor]
        if left<0 or left+wid>W or y+size*.6>H:raise ValueError((self.idx,x,y,s))
        checktxt.append((self.idx,left,y,wid,size,s))
        self.c.setFont(f,size);self.c.setFillColor(color(col))
        base=y+size*.344
        self.c.drawString(left,H-base,s)
        self.svg.append(f'<text x="{fmt(x)}" y="{fmt(base)}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="{fmt(size)}" font-weight="{700 if bold else 400}" fill="{col}" text-anchor="{dict(l="start",c="middle",r="end")[anchor]}" xml:space="preserve">{he(s)}</text>')
    def center(self,x,y,w,s,size=21,col=BODY,bold=0,pad=14):
        self.txt(x+w/2,y,s,size,col,bold,'c',w-pad*2)
    def box(self,x,y,w,h,lines,pal=NEUTRAL,white=False,bold=True,fs=22,sub=19,space=None,r=11,dash=False,left=False):
        if isinstance(lines,str):lines=[lines]
        self.rect(x,y,w,h,BG if white else pal[1],pal[2],r,1.7,dash)
        gap=space if space else min((h-24)/max(1,len(lines)-1),sub+10)
        for i,s in enumerate(lines):
            yy=y+h/2+gap*(i-(len(lines)-1)/2)
            col=pal[0] if i==0 else (BG if pal==DARK else BODY)
            if left:self.txt(x+17,yy,s,fs if i==0 else sub,col,bold and i==0,maxw=w-34)
            else:self.center(x,yy,w,s,fs if i==0 else sub,col,bold and i==0)
    def cap(self,x,y,text,pal=NEUTRAL,s=24,maxw=None):
        self.rect(x,y-12,6,24,pal[0],r=3)
        self.txt(x+18,y,text,s,pal[0],1,maxw=maxw)
    def panel(self,x,y,w,h,pal,title,note=''):
        self.rect(x,y,w,h,BG,pal[2],15,1.9)
        self.rect(x+1,y+1,w-2,54,pal[1],r=14)
        self.rect(x+1,y+25,w-2,30,pal[1])
        self.cap(x+20,y+28,title,pal,24)
        if note:self.txt(x+w-18,y+28,note,18,pal[0],1,'r')
    def tag(self,x,y,w,text,pal=NEUTRAL,h=35,size=18):
        self.rect(x,y,w,h,pal[1],r=6)
        self.center(x,y+h/2,w,text,size,pal[0],1,6)
    def image(self,x,y,w,h):
        self.c.drawImage(ImageReader(io.BytesIO(photo)),x,H-y-h,w,h)
        self.svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" xlink:href="data:image/jpeg;base64,{base64.b64encode(photo).decode()}"/>')
    def planes(self,x,y,side,pal,layers=3):
        for i in reversed(range(layers)):
            dx=x+i*6;dy=y-i*5
            self.rect(dx,dy,side,side,pal[1] if i else BG,pal[0],3,1.6)
        for i in range(1,4):
            self.line([(x+i*side/4,y),(x+i*side/4,y+side)],pal[2],1)
            self.line([(x,y+i*side/4),(x+side,y+i*side/4)],pal[2],1)
    def save(self):
        self.c.save()
        print('SMALL LABELS',warnings)
        for i,(page,x,y,w,s,txt) in enumerate(checktxt):
            for p,l,t,width,fs,desc in checktxt[i+1:]:
                if p!=page:break
                if abs(t-y)<(s+fs)*.46 and min(x+w,l+width)-max(x,l)>1:print('COLLISION',p,txt,desc)
        (T/'type.json').write_text(json.dumps(checktxt,ensure_ascii=False),'utf8')
