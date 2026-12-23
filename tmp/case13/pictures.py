from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
DATA = ROOT / "VOCdataset/trainval"
OUT = ROOT / "逐图改进与退步证据"
FONT = Path("C:/Windows/Fonts")
INK = "#1c2e3d"
MUTED = "#40576a"
PAPER = "#f4f6f7"
BORDER = "#c8d4d9"
UP = "#12705f"
DOWN = "#9b402c"
NAMES = "飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视或显示器".split()
VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
ZH = dict(zip(VOC,NAMES))


@lru_cache
def font(size,bold=False):
    return ImageFont.truetype(str(FONT / ("msyhbd.ttc" if bold else "msyh.ttc")),size)


def txt(draw,xy,value,size=22,color=INK,bold=False):
    draw.text(xy,str(value),font=font(size,bold),fill=color,anchor="lt")


def wrap(draw,xy,value,width,size=20,color=INK,bold=False,line_height=None):
    x,y=xy
    face=font(size,bold)
    line=""
    for ch in value:
        if ch=="\n" or (line and draw.textlength(line+ch,font=face)>width):
            txt(draw,(x,y),line,size,color,bold)
            y+=line_height or size+8
            line=""
            if ch=="\n": continue
        line+=ch
    if line:
        txt(draw,(x,y),line,size,color,bold)
        y+=line_height or size+8
    return y


def original_path(image_id):
    f=DATA/"trainval_images"/(image_id+".jpg")
    assert f.is_file(),f
    return f


def original(image_id):
    with Image.open(original_path(image_id)) as im:
        return im.convert("RGB")


def paste_fit(canvas,image,rect):
    x,y,w,h=rect
    canvas.paste("#e7edef",(x,y,x+w,y+h))
    factor=min(w/image.width,h/image.height)
    resized=image.resize((round(image.width*factor),round(image.height*factor)),Image.Resampling.LANCZOS)
    pos=(x+(w-resized.width)//2,y+(h-resized.height)//2)
    canvas.paste(resized,pos)
    return pos


def draw_box(image,coords,color,width=3):
    """Draw on the same zero-based continuous coordinate system as the decoded model output."""
    ans=image.copy()
    draw=ImageDraw.Draw(ans)
    x0,y0,x1,y1=coords
    box=(max(0,round(x0)),max(0,round(y0)),min(ans.width-1,round(x1)),min(ans.height-1,round(y1)))
    draw.rectangle(box,outline="#12282a",width=width+2)
    draw.rectangle(box,outline=color,width=width)
    return ans


def mask_color(image,binary,void):
    rgb=np.array(image.convert("RGB"))
    select=np.asarray(binary,dtype=bool) & ~void
    # Only the chosen foreground class is highlighted; all coordinates stay in original image space.
    base=(rgb*.64+np.array([20,27,37])*.36).astype(np.uint8)
    base[select]=(rgb[select]*.37+np.array([35,220,190])*.63).astype(np.uint8)
    base[void]=(rgb[void]*.22+np.array([227,227,227])*.78).astype(np.uint8)
    return Image.fromarray(base)


def plate(title,subtitle,height,width=1420):
    canvas=Image.new("RGB",(width,height),PAPER)
    d=ImageDraw.Draw(canvas)
    txt(d,(28,22),title,35,INK,True)
    txt(d,(29,72),subtitle,20,MUTED)
    return canvas


def block(canvas,top,h):
    ImageDraw.Draw(canvas).rounded_rectangle((17,top,canvas.width-17,top+h),radius=12,fill="white",outline=BORDER,width=1)
