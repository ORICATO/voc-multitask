"""Local entry point. Use only the bundled data and scripts for inference and environment checks."""
import os
from pathlib import Path
import runpy
import sys

home = Path(__file__).resolve().parents[1]
package = home / '模型与对照' / 'VOC_1214'
data = home / '复现数据'
source = package / 'src'
sys.dont_write_bytecode = True
os.environ['VOC_DATA'] = str(data / 'VOCdataset')
os.environ['RT_WEIGHTS'] = str(data / '预训练权重' / 'rtdetrv2_r50vd_6x_coco_ema.pth')
os.environ.setdefault('OMP_NUM_THREADS','4')
sys.path[:0] = [str(source), str(package / 'local' / 'lib')]
args = sys.argv[1:]
if not args or args[0] not in ('demo','predict','check'):
    raise SystemExit('Usage: python tools/run.py demo --open | predict <image> <folder> | check')
mode = args[0]
if mode=='check':
    os.environ['VOC_WORK'] = str(data / '预训练权重')
    script = source / 'reproduce.py'
    sys.argv = [str(script), 'check']
else:
    script = source / (mode+'.py')
    sys.argv = [str(script), *args[1:]]
runpy.run_path(str(script),run_name='__main__')
