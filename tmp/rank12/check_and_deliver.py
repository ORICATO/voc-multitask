import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from collect import HERE, OUTPUT, ROOT

skill=Path.home()/".codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1130.10127/skills/spreadsheets/container_tools"
ss=json.loads((HERE/"sheets.json").read_bytes())["sheets"]
raw=HERE/"ranking.xlsx"
source_md=HERE/"实验综合分排名.md"
stage=Path.cwd()/"outputs"/"ranking"
stage.mkdir(parents=True,exist_ok=True)
out=stage/"全部实验综合评分排名.xlsx"
shutil.copy2(raw,out)
common=[]
for s in ss:
    common += ["--print-support",s["name"]]
style=["--middle",*common]
formatter = str(skill/"set_default_font.py")
# Windows preserves directory ACL inheritance and has no Unix file-descriptor chmod.
shim = "import os,runpy,sys; p=sys.argv.pop(1); sys.path.insert(0,os.path.dirname(p)); os.fchmod=getattr(os,'fchmod',lambda fd,mode: None); runpy.run_path(p,run_name='__main__')"
subprocess.run([sys.executable,"-c",shim,formatter,str(out),*style],check=True)
checks=list(style)
for s in ss:
    checks+=["--title",s["name"]+"!B2:"+get_column_letter(len(s["headers"])+1)+"2","--gutter",s["name"]+"!A"]
subprocess.run([sys.executable,str(skill/"check_style.py"),str(out),*checks],check=True)
subprocess.run([sys.executable,str(skill/"check_worksheet_order.py"),str(out)],check=True)
book=load_workbook(out,data_only=True)
assert book.sheetnames==[s["name"] for s in ss]
total=0
sources=set()
for s,ws in zip(ss,book):
    h=s["headers"]
    assert ws.freeze_panes=="A7",ws.title
    table=list(ws.tables.values())[0]
    ref="B6:"+get_column_letter(len(h)+1)+str(6+len(s["rows"]))
    assert table.ref==ref and table.autoFilter.ref==ref,ws.title
    assert [ws.cell(6,i+2).value for i in range(len(h))]==h
    prev=None
    for i,expected in enumerate(s["rows"],7):
        assert len(expected)==len(h)
        actual=[ws.cell(i,j+2).value for j in range(len(h))]
        for a,b in zip(actual,expected):
            if isinstance(b,(float,int)):
                assert isinstance(a,(float,int)) and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-12),(ws.title,i,a,b)
            else:
                assert a==b or (a is None and b==""),(ws.title,i,a,b)
        if "名次" in h:
            rank,score=actual[:2]
            group=actual[h.index("评测口径")]
            if prev and prev[0]==group:
                assert rank>=prev[1] and score<=prev[2]+2e-10, (ws.title,i,rank,score)
            else:
                assert rank==1
            prev=(group,rank,score)
        for key in ["项目内来源路径","相对来源路径","来源"]:
            if key in h:
                src=actual[h.index(key)]
                if src:sources.add(src)
        total+=1
for source in sources:
    assert (ROOT/source).is_file(),source
b=book.worksheets[0]
assert sum(1 for _ in ss[0]["rows"])==303
assert b["B7"].value==1 and math.isclose(b["C7"].value,85.42579879837392)
assert len([l for l in source_md.read_text(encoding="utf-8-sig").split("## 课程 315 张原图完整排名")[1].split("## COCO")[0].splitlines() if l.startswith("| ")])==304
wb_output=OUTPUT/out.name
for source,dest in [(out,wb_output),(source_md,OUTPUT/source_md.name)]:
    shutil.copy2(source,dest)
    assert dest.read_bytes()==source.read_bytes()
print(f"Verified {len(ss)} sheets, {total} rows, {len(sources)} evidence files. Delivered:",wb_output)
