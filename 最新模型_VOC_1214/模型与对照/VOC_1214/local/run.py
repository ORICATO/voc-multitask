"""Convenience launcher for this workstation. Does not alter the Python installation."""
from pathlib import Path
import os,sys,runpy
here=Path(__file__).resolve().parent
src=here.parent/'src'
sys.path[:0]=[str(src),str(here/'lib')]
os.environ.setdefault('VOC_DATA',str(here.parent/'VOCdataset'))
target=sys.argv[1]
if target not in ('demo','predict','evaluate','selftest'):raise SystemExit('Unknown local command')
sys.argv=[str(src/(target+'.py'))]+sys.argv[2:]
runpy.run_path(sys.argv[0],run_name='__main__')
