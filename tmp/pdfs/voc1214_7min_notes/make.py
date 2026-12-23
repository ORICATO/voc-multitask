from pathlib import Path
from html import escape
import re, json, base64, csv, struct, hashlib
here=Path(__file__).resolve().parent
root=here.parents[2]/"最新模型_VOC_1214"
def read(name):return (here/name).read_text(encoding="utf-8-sig")
talk=json.loads(read("talk.json"))
source=Path("./VOC_1214_整体模型结构图.pdf")
assert hashlib.sha256(source.read_bytes()).hexdigest()=="836d61c6ddfd2474d15e60f5df8c4b08f9af82f228697574e4081b3411fb3b2c"
with open(root/'汇报数据/三任务协同消融.csv',encoding='utf-8-sig',newline='') as f:
 records=list(csv.DictReader(f))
assert all(r['数据范围']=='正式验证 315 张' for r in records[:3])
acc=[float(r['三项均值']) for r in records[:3]]
assert round(acc[1]-acc[0],2)==1.04 and round(acc[0],2)==88.87 and round(acc[1],2)==89.91
def fmt(sec): return f'{sec//60:02d}:{sec%60:02d}'
def textbreak(text):
    s=escape(text)
    s=re.sub(r'\{(.*?)\}',r'<span class="optional"><small>可略</small>\1</span>',s)
    return s
nav=articles=prints=''
for i,s in enumerate(talk):
    a,b=s['start'],s['end']
    assert a==(talk[i-1]['end'] if i else 0) and b>a
    name,title=s['name'],s['title']
    nav+=f'<button data-p="{i}" type="button"><i>{i+1:02d}</i><span>{name}<time>{fmt(a)} – {fmt(b)}</time></span></button>'
    img=(here/f'clear-{i+1}.png').read_bytes()
    assert struct.unpack('>II',img[16:24])==(2304,1297)
    slide="data:image/png;base64,"+base64.b64encode(img).decode()
    cueButtons=""
    script=''
    for n,(tag,box,text) in enumerate(s['cues']):
        area=(','.join(map(str,box)) if box else '')
        cueButtons+=f'<button class="cue" type="button" data-rect="{area}" aria-pressed="false"><span class="cue-name">{tag}</span><span class="words">{textbreak(text)}</span></button>'
        final=not box
        script+=('<em>06:10 收尾</em> ' if final else '')+textbreak(text)
    cueBits={
     0:'左上原图<br>底部三种结果',
     1:'上方四级特征<br>左分类，右分割',
     2:'左主头，右辅助<br>底部合并候选',
     3:'紫色区域模块<br>蓝、橙、绿三行',
     4:'上方师生对齐<br>下方冻结与部署'
    }
    prints+=f'<section><div class="prtitle"><strong>{fmt(a)} – {fmt(b)}</strong><h3>{i+1}　{name}</h3><span>{cueBits[i]}</span></div><p>{script}</p></section>'
    lastnote='<p class="origin">收尾数据来自项目的三任务协同消融表。验证集三项均值从 88.87% 升到 89.91%。这是补充分支和融合规则的合计变化。</p>' if i==4 else ''
    articles+=f'''
    <article data-start="{a}" data-end="{b}"{" hidden" if i else ""}>
     <div class="stage">
       <div class="stage-top"><span>PDF 第 {i+1} 页　·　{b-a} 秒</span><button class="expand" type="button" aria-label="放大第 {i+1} 页"><svg><use href="#zoom"/></svg>放大原图</button></div>
       <div class="slide"><img alt="{name}，来自原始结构图第 {i+1} 页" width="2304" height="1297" src="{slide}"><div class="focus" hidden></div></div>
       <div class="footer-slide"><button class="prev" type="button" {"disabled" if i==0 else ""}>← 上一页</button><div class="pace"><b>{fmt(b)} {'结束正文' if i==4 else '翻页'}</b><span class="pace-msg"></span></div><button class="next" type="button">{"结束排练" if i==4 else "下一页 →"}</button></div>
       <p class="tip"><b>指图</b>{s['tip']}</p>
       <details><summary>备答　{s['extra'][0]}</summary><p>{s['extra'][1]}</p></details>
     </div>
     <div class="notes">
      <div class="note-top"><span>第 {i+1} 页讲稿</span><span>点段落可标出对应位置</span></div>
      <h2>{title}</h2>
      <div class="cues">{cueButtons}</div>
      <p class="key"><b>一句话</b>{s['key']}</p>{lastnote}
     </div>
    </article>
    '''
assert b==390
words=''.join(c[2] for s in talk for c in s['cues'])
for x in [words,re.sub(r'\{[^}]*\}','',words)]:
 print('Characters excluding punctuation and spaces',len(re.sub(r'[^一-龥0-9a-zA-Z]','',x)))
out=read("layout.html").replace("@@css@@",read("style.css")).replace("@@js@@",read("timer.js")).replace("@@nav@@",nav).replace("@@pages@@",articles).replace("@@paper@@",prints)
assert "@@" not in out
fname=root/"模型结构图"/'VOC_1214_7分钟答辩排练.html'
if fname.exists():assert 'data-app="voc1214-five-page-rehearsal"' in fname.read_text(encoding="utf-8")[:150]
fname.write_text(out,encoding="utf-8",newline='\n')
print(fname, fname.stat().st_size)
