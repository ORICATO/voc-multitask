from pathlib import Path
import subprocess
p=Path('tmp/voc1214_cases').resolve()
s=Path('最新模型_VOC_1214/验证集逐图对比/VOC_1214_失败案例分析.html').read_text('utf8')
t=p/'testreport.html'
t.write_text(s.replace('</html>',"""<script>
window.addEventListener('load',()=>{
let a=[document.querySelectorAll('article[data-ready]').length]
q('#filters button:nth-child(2)').click();a.push(q('#count').textContent);q('input').value='2010_001514';select();a.push(q('#count').textContent);q('#reset').click();q('article button').click();q('article canvas').click();a.push(dlg.open,dlg.querySelector('canvas').width);dlg.close();document.title=a.join('/')
})</script></html>"""),encoding='utf8')
r=subprocess.run([r'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','--headless','--disable-gpu','--no-first-run','--disable-extensions','--user-data-dir='+str(p/'edge-report'),'--dump-dom',t.as_uri()],capture_output=True,timeout=22)
print(r.stdout[:300].decode('utf8','ignore'),r.stderr[:300])
