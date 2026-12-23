from pathlib import Path
import json,re,sys,collections,itertools
p=Path(__file__).parent
before,after=([json.loads(r) for r in Path(q).read_text('utf-8-sig').splitlines() if r.strip()] for q in (p/'before.ndjson',sys.argv[1]))
norm=lambda x:re.sub(r'\s+','',x)
assert len(before)==len(after)==36
nt,nm,tt=0,0,0
over=[]; diff=[]; non=[]
for i,(l,r) in enumerate(zip(before,after),1):
    assert l['id']==r['id']
    assert l['notes']==r['notes'],i
    def rows(x):return [z['text'].splitlines() for z in x['elements'] if z['kind']=='table']
    t1=rows(l);t2=rows(r)
    if i==17:
      table=[v.split('\t') for v in t2[0]]
      t2=[['\t'.join(s)for s in zip(*table)]]
    assert t1==t2,(i,t1,t2)
    tt+=len(t1)
    src={o['id']:o for o in l['elements']}
    dst={o['id']:o for o in r['elements']}
    for k,obj in src.items():
        if obj['kind']=='image':
           assert k in dst and obj.get('alt')==dst[k].get('alt'),(k,obj.get('alt'))
           nm+=1
        if not obj.get('text') or obj['kind']=='table':continue
        txt=norm(obj['text'])
        if txt=='深圳大学SHENZHENUNIVERSITY' and i==1:
           assert all(s in [v.get('text') for v in dst.values()] for s in ['深圳大学','SHENZHEN UNIVERSITY'])
           continue
        if txt=='深圳大学%02d'%i:txt='%02d'%i
        if not k in dst or txt!=norm(dst[k].get('text','')):diff.append((i,k,txt,dst.get(k,{}).get('text','')))
        nt+=1
    for k,obj in dst.items():
        if obj.get('text') and k not in src and obj['kind']!='table':non.append((i,obj.get('text')))
        pos=obj.get('position',{})
        if not pos:continue
        x,y,w,h=[pos[c] for c in ('left','top','width','height')]
        if x<-.5 or y<-.5 or x+w>1280.5 or y+h>720.5:over.append((i,k,'outside'))
        if obj.get('style',{}).get('color') in ('#980042','#006B66','#F6EDF1'):over.append((i,k,'old'))
    content=[(id,o['position']) for id,o in dst.items() if o['kind'] in {'table','textbox','image','chart'} and ('position' in o)]
    for (a,pa),(b,pb) in itertools.combinations(content,2):
        iw,ih=[min(pa[xy]+pa[wh],pb[xy]+pb[wh])-max(pa[xy],pb[xy]) for xy,wh in (('left','width'),('top','height'))]
        if iw>1 and ih>3:
            over.append((i,a,b,round(iw,1),round(ih,1)))
print('notes and slide order matched on',len(before),'slides. original text elements:',nt,'tables:',tt,'images:',nm)
print('differences',diff)
print('new',non)
print('area checks',len(over),over[:30])
print('All titles',collections.Counter([(e['style']['typeface'],e['style']['fontSize'],e['style']['color'])for s in after for e in s['elements'] if e.get('name')=='Title']))
print('Header locations',collections.Counter([(e['position']['left'],e['position']['top'])for s in after for e in s['elements'] if e.get('name')=='页码']))
