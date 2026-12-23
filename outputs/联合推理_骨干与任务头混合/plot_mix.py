"""Render a Chinese 7 × 8 heatmap of within-backbone three-task score differences."""
import argparse
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from report_mix import BACK, HEAD


HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE/"CloudStudio_T4"
COLS = ("cls","det","seg","cls_det","cls_seg","det_seg","all_heads","historical")
TITLES = ("分类","检测","分割","分类＋检测","分类＋分割","检测＋分割","三个头","背景偏置\n＋检测尺度")
NEG, ZERO, POS = (44,99,151), (249,248,245), (168,70,26)
TEXT, MUTED = (28,38,48), (70,85,97)


def gains(matrix):
    if set(matrix)!=set(BACK):
        raise ValueError("Expected seven distinct backbones")
    values=[]
    for b in BACK:
        if set(matrix[b])!=set(HEAD):
            raise ValueError(f"Expected native reference and eight edited head configurations in {b}")
        for k,cell in matrix[b].items():
            metrics=[cell[f] for f in ("macro_f1","map50","miou","mean")]
            if (cell["n"]!=315 or not all(math.isfinite(v) and 0<=v<=100 for v in metrics)
                    or not math.isclose(sum(metrics[:3])/3,metrics[-1],abs_tol=1e-5)):
                raise ValueError(f"Invalid evaluation in {b}/{k}")
        ref=matrix[b]["none"]["mean"]
        values.append([matrix[b][k]["mean"]-ref for k in COLS])
    return values


def _font(size,bold=False):
    folder=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    for file in (("msyhbd.ttc","Dengb.ttf","simhei.ttf") if bold else ("msyh.ttc","Deng.ttf","simhei.ttf")):
        if (folder/file).is_file():
            return ImageFont.truetype(str(folder/file),size)
    raise FileNotFoundError("A Chinese Windows font is required (Microsoft YaHei, DengXian or SimHei)")


def _bound(values):
    extent=max(abs(d) for row in values for d in row)
    if extent < 1.e-8:
        return .0001
    unit=10**math.floor(math.log10(extent))
    return math.ceil(10*extent/unit)/10*unit


def _color(value,bound):
    alpha=min(1.,abs(value)/bound)
    end=POS if value>=0 else NEG
    return tuple(round(a+alpha*(b-a)) for a,b in zip(ZERO,end))


def _label_color(rgb):
    linear=[((v/255+.055)/1.055)**2.4 if v/255>.04045 else v/255/12.92 for v in rgb]
    luminance=sum(a*b for a,b in zip(linear,(.2126,.7152,.0722)))
    return (255,255,255) if luminance<.205 else (14,20,27)


def _number(x):
    return "0.0000" if abs(x)<.00005 else f"{x:+.4f}".replace("-","−")


def plot(source,output):
    data=gains(json.loads(Path(source).read_bytes()))
    bound=_bound(data)
    image=Image.new("RGB",(2016,1180),"white")
    draw=ImageDraw.Draw(image)
    title=_font(52,True); sub=_font(29); header=_font(30,True)
    colfont=_font(28); rowfont=_font(33); numbers=_font(31)
    foot=_font(25); axis=_font(24)
    draw.text((76,42),"任务头编辑带来的三任务平均分变化",font=title,fill=TEXT)
    draw.text((78,126),"315 张验证原图   ·   每格按同一骨干、原任务头的得分计算差值   ·   单位为百分点",
              font=sub,fill=MUTED)
    x0,y0,cw,ch,gap=340,314,198,88,22
    def cell_x(j):
        return x0+j*cw+(gap if j==7 else 0)
    last=cell_x(7)
    draw.text((x0+3.5*cw,219),"本轮局部任务头编辑",font=header,fill=TEXT,anchor="mm")
    draw.text((last+cw/2,219),"历史校准",font=header,fill=TEXT,anchor="mm")
    draw.line((x0,245,x0+7*cw-3,245),fill=(145,156,163),width=2)
    draw.line((last,245,last+cw-3,245),fill=(78,88,98),width=4)
    draw.text((78,286),"共享骨干",font=header,fill=TEXT,anchor="lm")
    for j,name in enumerate(TITLES):
        center=cell_x(j)+cw/2
        if "\n" in name:
            draw.multiline_text((center,281),name,font=_font(23),fill=MUTED,anchor="mm",align="center",spacing=1)
        else:
            draw.text((center,281),name,font=colfont,fill=MUTED,anchor="mm")
    for i,(name,row) in enumerate(zip(BACK.values(),data)):
        y=y0+i*ch
        draw.text((78,y+ch/2),name,font=rowfont,fill=TEXT,anchor="lm")
        for j,value in enumerate(row):
            x=cell_x(j)
            color=_color(value,bound)
            draw.rectangle((x,y,x+cw-3,y+ch-3),fill=color)
            draw.text((x+cw/2,y+ch/2),_number(value),font=numbers,fill=_label_color(color),anchor="mm")
    legend_x,legend_y,legend_w=750,988,650
    draw.text((legend_x-32,legend_y+10),"降低",font=axis,fill=MUTED,anchor="rm")
    draw.text((legend_x+legend_w+32,legend_y+10),"提高",font=axis,fill=MUTED,anchor="lm")
    for dx in range(legend_w+1):
        v=bound*(2*dx/legend_w-1)
        draw.line((legend_x+dx,legend_y,legend_x+dx,legend_y+22),fill=_color(v,bound))
    for pos,val in ((0,-bound),(.5,0.),(1.,bound)):
        x=legend_x+pos*legend_w
        draw.line((x,legend_y+22,x,legend_y+30),fill=MUTED,width=2)
        draw.text((x,legend_y+36),"0" if val==0 else f"{val:+.4g}".replace("-","−"),
                  font=axis,fill=MUTED,anchor="mt")
    draw.line((77,1085,1939,1085),fill=(214,221,225),width=2)
    draw.text((78,1111),"综合分取分类 Macro-F1、检测 mAP@0.50 和分割 mIoU 的等权平均。",
              font=foot,fill=MUTED)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_name(output.name+".partial")
    image.save(temp,format="PNG",dpi=(180,180))
    temp.replace(output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,default=DEFAULT_DIR/"mix_metrics.json")
    cli.add_argument("--output",type=Path,default=DEFAULT_DIR/"混合编辑增益.png")
    args=cli.parse_args()
    plot(args.input,args.output)
    print(args.output)
