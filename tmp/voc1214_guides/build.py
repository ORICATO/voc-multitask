"""Build two offline reports. All embedded figures and measurements use the archive."""
from facts import *
names=['模型特点','训练策略']
files=['VOC_1214_'+s+'.html' for s in names]
sections=[[('overview','共享骨干'),('detector','双检测头'),('refine','区域协同'),('transfer','特征蒸馏'),('results','模型对比')],
          [('split','数据划分'),('stages','两阶段训练'),('supervision','损失与蒸馏'),('choice','选模依据'),('evaluation','复核与评估')]]
def icon(key):
    return '<svg aria-hidden="true" class="i"><use href="#i-'+key+'"/></svg>'
def btns(group,pairs,sel=0,label='选择视图',classes=''):
    inner=''.join(f'<button type="button" data-key="{key}" aria-pressed="{"true" if i==sel else "false"}">{text}</button>' for i,(key,text) in enumerate(pairs))
    return f'<div class="switch {classes}" data-switch="{group}" role="group" aria-label="{label}">{inner}</div>'
def zoom(id,title='放大查看',compact=False):
    return f'<button type="button" data-zoom="{id}" class="action zoom" aria-label="{title}">{icon("zoom")}{"" if compact else "放大"}</button>'
def table(headers,lines,cls=''):
    header=''.join(f'<th scope="col">{s}</th>' for s in headers)
    body=''
    for typ,first,*cols in lines:
        assert len(cols)==len(headers)-1
        body+=f'<tr class="{typ}"><th scope="row">{first}</th>'+''.join(f'<td data-label="{h}">{s}</td>' for h,s in zip(headers[1:],cols))+'</tr>'
    return f'<div class="table-wrap {cls}"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'
def sign(v):
    return ('+' if v>0 else '−' if v<0 else '')+f'{abs(v):.2f}'
def number(v,shift):
    if shift:return f'<span class="{"pos" if v>0 else "neg"}">{sign(v)}</span>'
    return f'{v:.2f}'
def metrics(first,lines):
    parts=[(typ,k,*[number(x,typ=='delta') for x in v]) for typ,k,v in lines]
    return table([first,'Macro-F1','mAP50','mIoU','三项均值','mAP75'],[(typ,k,*[v+('' if typ=='delta' else '<span class="unit">%</span>') for v in (a,b,d,e,c)]) for typ,k,a,b,c,d,e in parts],'scores')
def diff(label,a,b,v1,v2):
    return metrics(label,[('',a,v1),('focus',b,v2),('delta','<span>变化<span class="pp">（百分点）</span></span>',delta(v2,v1))])
def download(label,path,filename=None):
    if isinstance(path,Path):
        filename=filename or path.name
        src=uri(path)
    else:src='data:text/csv;charset=utf-8;base64,'+b64(('\ufeff'+path).encode('utf-8'))
    return f'<a class="action file" download="{filename}" href="{src}">{icon("down")}{label}</a>'
def gallery(keys):
    cards=[]; tabs=[]
    for i,key in enumerate(keys):
        path=next((FIG/'SVG').glob(f'{key:02d}_*.svg'))
        raw=read(path)
        assert not re.search(r'(?:href|src)="(?!data:|#)',raw) and '<script' not in raw
        title=path.stem.split('_',1)[1]
        tabs.append((key,['','全图','骨干与任务头','双检测头','区域精修','训练与蒸馏'][key]))
        hide=' hidden' if i else ''
        cards.append(f'<img id="fig{key}" data-pane="{key}" class="diagram" src="{uri(path)}" alt="{title}"{hide}>')
    switch=btns('atlas',tabs,label='模型结构图') if len(keys)>1 else '<strong>训练流程图</strong>'
    return f'<figure class="atlas"><figcaption>{switch}{zoom("atlas","放大当前结构图")}</figcaption><div id="atlas">{"".join(cards)}</div></figure>'
def pack(n):
    stats=[[('576 × 576','','输入尺寸'),('89.91','%','验证均值 · 315 张'),('85.77','%','本地测试 · 700 张')],
           [('1,258','张','全量训练集'),('40','轮','联合训练'),('30','轮','分支训练')]][n]
    nav=''.join(f'<a href="#{key}">{text}</a>' for key,text in sections[n])
    facts=''.join(f'<div><dt>{d}</dt><dd>{v}<small>{u}</small></dd></div>' for v,u,d in stats)
    title=['模型特点与推理流程','训练策略与选模依据'][n]
    summary=['每张图只经过一次 ConvNeXt V2-Base。两个检测头分别侧重边界定位和小目标候选，区域模块再利用分类、检测和分割信息修正结果。','先在训练集内部确定轮次和融合规则，再用全部训练图重训。第一阶段联合更新骨干和三个任务头，第二阶段固定第 30 轮的基础模型，训练辅助检测和区域精修分支。'][n]
    labels=['多标签分类 <b>·</b> 目标检测 <b>·</b> 语义分割','四折划分 <b>·</b> 联合训练 <b>·</b> 区域精修'][n]
    vals=dict(title=title,description=summary,kicker=labels,facts=facts,nav=nav,first=sections[n][0][0],other=names[1-n],otherfile=files[1-n],
      name=names[n],page=['model','training'][n],css=read(HERE/'style.css')+'\n'+read(HERE/'print.css'),js=read(HERE/'app.js'))
    if n==0:
        vals.update(image=sample,mask=pred_mask,
        layers=btns('view',[('orig','原图'),('box','检测框'),('mask','分割'),('both','叠加')],3,'验证图预测图层','inverse'),
        atlas=gallery([1,2,3,4]),
        trig=''.join(f'<div data-id="{i}" class="bin"><div class="histcol"><span style="height:{70 if i==3 else 30 if i==4 else 0}%"><b>{("70%" if i==3 else "30%" if i==4 else "")}</b></span></div><small>{i}</small></div>' for i in range(17)),
        fusion=diff('315 张验证图','基础三头','完整输出',native,formal),
        kd=diff('三折均值','无蒸馏','检测特征蒸馏',noks,yesks),
        vs=diff('700 张本地测试','E27C-R','VOC_1214',oldtest,testing),
        vv=diff('315 张验证','E27C-R','VOC_1214',oldval,formal),
        case=uri(MODEL/'validation'/f'{case}.png'),
        srcM=download('整模型对比',REPORT/'整模型对比.csv')+download('协同消融',REPORT/'三任务协同消融.csv')+download('蒸馏对照',REPORT/'蒸馏对照.csv')+download('推理参数',MODEL/'recipe/recipe.json'))
    else:
        vals.update(curveBtns=btns('metric',[(4,'三项均值'),(1,'mAP50'),(2,'mAP75'),(3,'mIoU'),(0,'F1')],0,'切换开发折指标','inverse'),
            ckpt=metrics('主阶段轮次',[('focus' if e==30 else '',f'第 {e} 轮',curve[e]) for e in [20,30,40]]),
            atlas=gallery([5]),dcurve=json.dumps(list(curve.values())),
            losses=json.dumps([[float(r['total']) for r in jointlog],[sum(float(r[k])*w for k,w in zip(('edge','quality','category','mask','focal','giou','confidence'),(1,1.4,1,.85,1,2,1))) for r in roilog]]),
            lr=json.dumps([[float(r['head_lr']) for r in jointlog],[float(r['lr']) for r in roilog]]),
            kd=diff('基础三头','无蒸馏','检测特征蒸馏',noks,yesks),
            aug=metrics('增强对照',[('','无随机增强',aug[0]),('','基础增强',aug[1]),('focus','完整增强',aug[2])]),
            dev=table(['完整配置','输入边长','三项均值','最低折','折间标准差','mAP75'],
               [('focus' if code=='D576' else '', ('蒸馏' if code[0]=='D' else '无蒸馏'),size,*[f'{v:.2f}' for v in pct(dev[code],['mean','worst','sd','AP75'])]) for code,size in [('Aext512',512),('D512',512),('Aext',576),('D576',576)]],'scores choices'),
            evals=metrics('完整输出',[('','内部复核 · 314 张',scores['review']),('focus','正式验证 · 315 张',formal),('','本地测试 · 700 张',testing)]),
            srcT=download('锁定配置',MODEL/'recipe/locked.json')+download('联合训练日志',FULL/'loss.csv','Full_联合训练.csv')+download('分支训练日志',FULL/'regions/loss.csv','Full_区域精修.csv')+download('逐折成绩',EXP/'development_by_fold.csv')+download('各轮成绩',EXP/'checkpoint_scores.csv')+download('增强消融',REPORT/'数据增强消融.csv'))
    def insert(s):return re.sub(r'@@(\w+)@@',lambda m:str(vals[m[1]]),s)
    content=read(HERE/(vals['page']+'.html'))
    html=insert(read(HERE/'layout.html').replace('@@body@@',content))
    assert '@@' not in html and 'http://' not in html.replace('http://www.w3.org/2000/svg','')
    target=BASE/files[n]
    if target.exists() and 'name="generator" content="VOC_1214 guides"' not in read(target):
        raise FileExistsError(target)
    target.write_text(html,encoding='utf-8',newline='\n')
    print(target.name,target.stat().st_size)
for n in [0,1]:pack(n)
