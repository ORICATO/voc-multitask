import io
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(r'大作业')
VAL = ROOT / '第21轮 Cloud Studio 验证'
DATA = ROOT / 'VOCdataset/trainval'
WORK = Path(__file__).resolve().parent
OUT = WORK / '第21轮多任务基线模型错误分析.docx'
rows = {r['image_id']: r for r in map(json.loads, (VAL/'per_image.jsonl').read_text(encoding='utf8').splitlines())}
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
sec.footer_distance = Inches(.43)
props = doc.core_properties
props.title = '第21轮多任务基线模型错误分析'
props.subject = 'VOC 验证集的目标检测、语义分割与多标签分类错误'
props.author = ''


def style(name, size, cn='宋体', bold=False):
    styles = doc.styles
    st = styles[name] if name in styles else styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    st.font.name = 'Times New Roman'
    st.font.size, st.font.bold, st.font.color.rgb = Pt(size), bold, RGBColor.from_string('1A2024')
    fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for k in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
        fonts.attrib.pop(qn('w:'+k), None)
    for k,v in [('ascii','Times New Roman'),('hAnsi','Times New Roman'),('eastAsia',cn)]:
        fonts.set(qn('w:'+k),v)
    pf = st.paragraph_format
    pf.line_spacing = 1.12
    pf.space_before, pf.space_after = Pt(0), Pt(6)
    pf.widow_control = True
    return st


style('Normal',12)
title = style('Title',18,'黑体',True)
for b in title.element.xpath('./w:pPr/w:pBdr/w:bottom'): b.set(qn('w:val'),'nil')
h = style('Heading 1',15,'黑体',True)
h.paragraph_format.space_before = Pt(6)
sub = style('Heading 2',12,'黑体',True)
sub.paragraph_format.space_before = Pt(3)
caption = style('证据图注',10)
caption.paragraph_format.space_after = Pt(8)
caption.font.color.rgb = RGBColor.from_string('354451')
srcstyle = style('数据来源',10)
style('表格数据',11)
style('Footer',9)
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.add_run('第 ')
field=OxmlElement('w:fldSimple')
field.set(qn('w:instr'),'PAGE')
fp._p.append(field)
fp.add_run(' 页')


def p(txt): return doc.add_paragraph(txt)


def heading(txt, page=False):
    par = doc.add_heading(txt,level=1)
    if page: par.paragraph_format.page_break_before = True
    return par


def sources(links):
    par=doc.add_paragraph(style='数据来源')
    for i,(label,path) in enumerate(links):
        assert path.exists(), path
        if i: par.add_run('　')
        target=quote(path.relative_to(ROOT).as_posix(),safe='/')
        rid=doc.part.relate_to(target,RT.HYPERLINK,is_external=True)
        link=OxmlElement('w:hyperlink')
        link.set(qn('r:id'),rid)
        run=OxmlElement('w:r')
        pr=OxmlElement('w:rPr')
        col=OxmlElement('w:color'); col.set(qn('w:val'),'225A72'); pr.append(col)
        un=OxmlElement('w:u'); un.set(qn('w:val'),'single'); pr.append(un)
        run.append(pr)
        t=OxmlElement('w:t'); t.text=label; run.append(t); link.append(run); par._p.append(link)


def table(headers, values, widths):
    tbl=doc.add_table(rows=0,cols=len(widths))
    tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit=False
    for c,w in zip(tbl.columns,widths): c.width=Inches(w)
    pr=tbl._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for k in ('top','left','bottom','right','insideH','insideV'):
        b=OxmlElement('w:'+k); b.set(qn('w:val'),'single'); b.set(qn('w:sz'),'4'); b.set(qn('w:color'),'D2DADD'); borders.append(b)
    pr.append(borders)
    for i,rec in enumerate([headers,*values]):
        row=tbl.add_row()
        if i==0: row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for j,(cell,txt,w) in enumerate(zip(row.cells,rec,widths)):
            cell.width=Inches(w)
            par=cell.paragraphs[0]; par.style='表格数据'
            par.paragraph_format.space_after=Pt(3); par.paragraph_format.space_before=Pt(3)
            par.alignment=WD_ALIGN_PARAGRAPH.RIGHT if j else WD_ALIGN_PARAGRAPH.LEFT
            par.add_run(txt).bold=(i==0)
            if i==0:
                sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E9EFF1'); cell._tc.get_or_add_tcPr().append(sh)
    return tbl


def original(iid): return Image.open(DATA/'trainval_images'/f'{iid}.jpg').convert('RGB')
def gtmask(iid): return np.asarray(Image.open(DATA/'trainval_segmentations'/f'{iid}.png'))
def pmask(iid): return np.asarray(Image.open(VAL/'predicted_masks'/f'{iid}.png'))
def overlay(im, pairs):
    arr=np.array(im)
    for mask,color in pairs: arr[mask]=np.rint(.37*arr[mask]+.63*np.asarray(color)).astype('uint8')
    return Image.fromarray(arr)


def pair(left,leftlabel,right,rightlabel,cap,height=330):
    width=588; gap=18
    sheet=Image.new('RGB',(width*2+gap,height+45),'white')
    pen=ImageDraw.Draw(sheet)
    for i,(im,txt) in enumerate(((left,leftlabel),(right,rightlabel))):
        x=i*(width+gap)
        pen.rectangle((x,0,x+width-1,height-1),fill='#F4F5F5')
        im=im.copy(); im.thumbnail((width,height), Image.Resampling.LANCZOS)
        sheet.paste(im,(x+(width-im.width)//2,(height-im.height)//2))
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
        pen.text((x+width/2,height+5),txt,font=font,fill='#273740',anchor='mt')
    stream=io.BytesIO(); sheet.save(stream,format='PNG'); stream.seek(0)
    par=doc.add_paragraph(); par.alignment=WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next=True
    par.paragraph_format.space_before=Pt(3); par.paragraph_format.space_after=Pt(1)
    par.add_run().add_picture(stream,width=Inches(6.48))
    doc.add_paragraph(cap,style='证据图注')


doc.add_paragraph('第21轮多任务基线模型错误分析',style='Title')
p('对 ConvNeXt V2-Base 第21轮模型的 315 张验证图逐一核对后，三个任务呈现不同的错误模式。小目标更容易漏检；椅子的局部结构常被分成背景，软垫扶手椅又容易与沙发混淆；图像级分类有时漏报已被检测头正确定位的物体。')
p('本次复评使用 Cloud Studio 的 Tesla T4 和 FP32。分类宏 F1 为 0.8761，检测 mAP@0.5 为 0.7884，分割 mIoU 为 0.8219，三项均值为 0.8288。统计范围是基线代码划出的验证集，模型文件为 best_epoch21_model.pth。')
sources([('复评指标及设置',VAL/'metrics.json'),('本次验证的 315 个图像 ID',VAL/'val_ids.txt')])
heading('一、小目标漏检与检测框定位偏差')
p('用标注框面积除以原图面积，对 676 个真实物体分组。同类别预测框和标注框一对一匹配，交并比（IoU）达到 0.5 算检出。共漏掉 62 个物体，最小一组的漏检率达到 43.4%。')
table(['标注框占原图面积','真实物体数','漏检数','漏检率'],[
    ['不足 1%','53','23','43.4%'],['1% 至不足 5%','122','21','17.2%'],['5% 及以上','501','18','3.6%']], [2.4,1.4,1.25,1.45])
p('盆栽的检测 AP 为 0.4178。46 个盆栽中有 10 个未匹配成功，分布在 7 张图里，其中 9 个盆栽的框占图不足 5%。下图给出两种情形：远处的小盆栽没有被定位，近处的大盆栽则只被框出了花朵部分。')
left=original('2008_008770'); dr=ImageDraw.Draw(left)
for box in rows['2008_008770']['detection']['ground_truth']:
    if box['class']=='pottedplant': dr.rectangle(box['xyxy'],outline='#F83D33',width=3)
right=original('2010_002379'); dr=ImageDraw.Draw(right); dr.rectangle((1,1,right.width-2,right.height-2),outline='#228E4C',width=4)
preds=rows['2010_002379']['detection']['predictions']
box=max((b for b in preds if b['class']=='pottedplant'),key=lambda b:(b['xyxy'][2]-b['xyxy'][0])*(b['xyxy'][3]-b['xyxy'][1]))
dr.rectangle(box['xyxy'],outline='#EB4A38',width=4)
pair(left,'2008_008770　窗边的两处盆栽标注',right,'2010_002379　整株标注与局部预测',
     '图 1　左图红框中的盆栽仅为 16×19 和 20×20 像素。右图绿框是整幅图的盆栽标注，红框是与它重合最多的同类预测框，IoU 为 0.428，低于检出要求。',290)

heading('二、椅子分割中的背景与家具混淆',page=True)
p('在全部验证图的有效标注区域内，共有 720,971 个真实椅子像素，模型找回 378,014 个，像素召回率为 52.4%。椅子类别 IoU 为 0.4609。下表只统计漏掉的 342,957 个椅子像素，并排除标为 255 的忽略区域。')
table(['真实椅子像素被预测为','像素数','占漏分椅子像素'],[
    ['背景','255,706','74.6%'],['沙发','79,734','23.3%'],['其余类别','7,517','2.2%']], [2.85,1.45,2.2])
doc.add_heading('局部椅子结构被归入背景',level=2)
p('32 张含椅子分割标注的图中，有 6 张椅子 IoU 为 0，模型在这 6 张图的有效区域内都没有输出椅子像素。图 2 中木椅从画面边缘伸入，32,687 个椅子像素全部被分到背景。它占有效画面的 19.3%；另一张图 2009_004228 中木椅仅占 2.93%，IoU 却达到 0.960。椅子轮廓是否完整值得结合原图考察。')
iid='2008_000273'; im=original(iid); g=gtmask(iid); q=pmask(iid)
pair(overlay(im,[(g==9,(255,205,0))]),'真实椅子区域',overlay(im,[( (q==9)&(g!=255),(255,205,0))]),'模型输出的椅子区域',
     '图 2　2008_000273。黄色表示椅子，右图没有黄色区域。',222)
doc.add_heading('软垫扶手椅与沙发混淆',level=2)
p('图 3 中自行车挡在红棕色扶手椅前，后方还有同色沙发。模型将 37,444 个真实椅子像素中的 28,511 个判为沙发，占 76.1%，该图椅子 IoU 仅为 0.005。')
iid='2010_001514'; im=original(iid); g=gtmask(iid); q=pmask(iid)
pair(overlay(im,[(g==9,(255,205,0)),(g==18,(55,152,255))]),'真实标注',overlay(im,[((q==9)&(g!=255),(255,205,0)),((q==18)&(g!=255),(55,152,255))]),'模型预测',
     '图 3　2010_001514。黄色表示椅子，蓝色表示沙发。',222)
sources([('验证集分割预测',VAL/'predicted_masks'),('数据集分割标注',DATA/'trainval_segmentations')])

heading('三、多标签分类中的目标漏报与标注差异',page=True)
p('315 张图中有 79 张至少判错一个类别，共有 83 次漏报和 20 次多报。一次漏报指一张图的一个真实正类未达到分类阈值 0.5。按图像和正类计数，同一图内的同类实例只算一次，困难标签不参与分类统计。')
p('对每个真实正类，取它在该图中最大的标注框衡量尺寸。最大框仍占图不足 5% 时，漏报率为 72.9%；达到 5% 时，漏报率为 10.5%。')
table(['该类最大标注框占图面积','图像与正类组合数','分类漏报数','漏报率'],[
    ['不足 5%','59','43','72.9%'],['5% 及以上','381','40','10.5%']], [2.5,1.65,1.2,1.15])
doc.add_heading('同一物体在三个任务头上的表现不同',level=2)
p('83 次分类漏报中，有 68 次在同一张图里至少有一个同类检测框正确匹配。图 4 左侧的盆栽分类概率为 0.258，低于 0.5，但检测头已定位到盆栽，分割 IoU 也达到 0.981。83 次漏报中有 58 次概率低于 0.1，只有 4 次落在 0.4 至不足 0.5 之间。即使将阈值降至 0.4，也只能找回其中 4 次。')
doc.add_heading('骑手案例中存在跨任务标注冲突',level=2)
p('图 4 右侧清楚可见摩托车骑手。分类文件把该图的“人”标为负类（−1），同一张图的分割标注却包含 8,480 个人物像素。模型给“人”的分类概率接近 1，按分类标签计为多报。这一例有原图和像素标注支持，应单独记录为标注口径冲突。')
iid='2008_005345'; left=original(iid); dr=ImageDraw.Draw(left)
for b in rows[iid]['detection']['predictions']:
    if b['class']=='pottedplant' and b['matched_gt_index'] is not None: dr.rectangle(b['xyxy'],outline='#008F51',width=4)
iid='2008_005245'; right=overlay(original(iid),[(gtmask(iid)==15,(255,205,0))])
pair(left,'2008_005345　正确匹配的盆栽检测框',right,'2008_005245　骑手的人物像素标注',
     '图 4　左图绿框来自检测预测；右图黄色来自人工分割标注。',262)
sources([('逐图预测与类别概率',VAL/'per_image.jsonl'),('逐图错误索引',VAL/'error_index.csv'),('人物分类标注',DATA/'trainval_classification/person_trainval.txt')])
doc.save(OUT)
print(OUT.name)
