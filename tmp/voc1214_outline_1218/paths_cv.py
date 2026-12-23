from pathlib import Path
import json,csv,os,sys
root = Path.cwd()
m = root / '最新模型_VOC_1214/模型与对照/VOC_1214'
base = m.parent.parent
d = base/'复现数据/VOCdataset'
out = root / 'outputs/课堂汇报素材/VOC_1214_课堂汇报大纲'
fig = out/'配图'
tb = out/'数据'
temp = root/'tmp/voc1214_outline_1218'
def readcsv(f):
    with f.open(encoding='utf-8-sig',newline='') as fd:
        return list(csv.DictReader(fd))
def readjs(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
