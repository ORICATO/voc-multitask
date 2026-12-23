import json,sys,collections,itertools,csv,re
from pathlib import Path
w=Path(__file__).parent
before=[json.loads(line) for line in (w/'before.ndjson').read_text('utf8').splitlines()]
a=[json.loads(line) for line in Path(sys.argv[1]).read_text('utf8').splitlines()]
assert len(a)==21
titles=[];tables={};issues=[];fonts=set();tm=0;ner=0
for i,r in enumerate(a,1):
    els=r['elements'];notes=r['notes']['text']
    def elem(k):return [e for e in els if e.get('name')==k]
    title=elem('Title')[0]['text']
    titles.append(title.replace('\n',''))
    xx=notes.split('Sources')[0]
    ner+=len(xx)
    assert '建议用时' in xx and 'Notes' in xx and '平台' not in notes
    s,m,ss=map(int,re.search('建议用时 (\\d+) 秒，累计约 (\\d+) 分 (\\d+) 秒',xx).groups());tm+=s
    assert tm==m*60+ss,(i,tm,ss)
    assert not elem('页码') and not elem('说明'),i
    content=[]
    for o in els:
        if o['kind']=='table':tables[i]=[row.split('\t') for row in o['text'].splitlines()]
        tx=o.get('text','')
        assert not any(c in tx+notes for c in ['undefined','？','?']), (i,tx)
        assert not any(b in tx for b in ['平台','完整增强','基础增强','Mosaic','C 组','占位符','XXX'])
        if tx and o['kind']=='textbox':
            fonts.add(o['style'].get('typeface','?'))
            if o['style']['fontSize']<19.32 and o['name'] not in ['TextBox 3','TextBox 4','说明','校名英文','数据来源']:print('small',i,tx)
        if 'position' in o:
            z=o['position']
            if z['top']<-.2 or z['left']<-.2 or z['width']+z['left']>1280.1 or z['height']+z['top']>720.1:issues.append([i,'bounds',o['id']])
            if o['kind'] in ('table','chart','image','textbox'):content.append((o['id'],z))
    for (x,p),(y,q) in itertools.combinations(content,2):
        iw,ih=[min(p[u]+p[v],q[u]+q[v])-max(p[u],q[u]) for u,v in [('left','width'),('top','height')]]
        if iw>1 and ih>1:issues.append([i,'pair',x,y,round(iw),round(ih)])
def rd(s):return list(csv.reader(Path('最新模型_VOC_1214/汇报数据',s+'.csv').open(encoding='utf-8-sig')))
aug=rd('数据增强消融')
for j,v in enumerate([7,8,10]):
    vals=[aug[v][k]for k in (4,5,7,8)]
    assert tables[12][j+1][1:]==[(f'{float(k):+.2f}'if j==2 else f'{float(k):.2f}%') for k in vals]
sy=rd('三任务协同消融')
for j,v in enumerate([3,4,6,7]):assert tables[14][j+1][1:]==[f'{float(sy[q][v]):.2f}%' for q in (1,2)]+[f'{float(sy[3][v]):+.2f}']
old=rd('整模型对比')
for i in [1,2]:
    assert tables[15][i][1:]==[f'{float(old[i][z]):.2f}%' for z in [3,4,6,7]]
print('n,fonts,time,spoken text',len(a),fonts,divmod(tm,60),ner)
print('tables checked; positions',issues)
print('lower left elements',[(e['id'],i)for i,s in enumerate(a,1) for e in s['elements'] if e.get('text') and e['position']['top']>638 and e['position']['left']<1000])
print('titles',titles)
print('project slide details',[(i+1,len([t for t in s['elements'] if t['kind']=='chart'])) for i,s in enumerate(a) if any(t['kind']=='chart' for t in s['elements'])])


