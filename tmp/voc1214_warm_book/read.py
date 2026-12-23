import sys,json
from pathlib import Path
w=Path(__file__).parent
d=[json.loads(i)for i in (w/'before.ndjson').read_text('utf8').splitlines() if i.strip()]
a,b,md=map(int,sys.argv[1:4])
for n in range(a,b+1):
    ss=d[n-1]
    print('----',n,ss['id'])
    for j,e in enumerate(ss['elements']):
        if 1<n<37 and n!=32 and j<8 and j!=4 and not md:continue
        pos=e.get('position',{});style=e.get('style',{})
        f=[j,e['kind'][:2],'/'.join(str(round(pos.get(k,0))) for k in ['left','top','width','height']),str(round(style.get('fontSize',0),1))+' '+style.get('color',''),e.get('text',e.get('alt','')).replace('\n','_')[:(96 if e['kind']!='table'else 66)]]
        print(*f)

