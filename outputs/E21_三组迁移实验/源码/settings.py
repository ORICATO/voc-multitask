"""Files and invariants for the E21 transfer study."""
import os,hashlib,json,random
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=Path(os.environ.get("E21_WORK",ROOT/"work"))
DATA=Path(os.environ.get("VOC_DATA",ROOT/"VOCdataset"))
WEIGHT=Path(os.environ.get("E21_WEIGHTS",ROOT/"best_epoch21_model.pth"))
NAMES="aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
ZH="飞机 自行车 鸟 船 瓶子 公交车 汽车 猫 椅子 牛 餐桌 狗 马 摩托车 人 盆栽 羊 沙发 火车 电视".split()
def digest(f):
    with open(f,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding="utf-8-sig"))
def write(f,obj):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_suffix(f.suffix+".tmp")
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist()),encoding="utf8")
    t.replace(f)
def ids(split):
    f=ROOT/(split+"_ids.txt")
    values=f.read_text(encoding="utf-8-sig").split()
    if len(set(values))!=len(values) or len(values)!={"train":1258,"validation":315,"development":157,"review":158}[split]:
        raise ValueError(f"Bad split {split}")
    return values
def check_splits():
    allids=(DATA/"split_trainval.txt").read_text(encoding="utf-8-sig").split()
    random.Random(42).shuffle(allids)
    train,val=ids("train"),ids("validation")
    assert train+val==allids and not set(train).intersection(val)
    assert set(val)==set(ids("development")) | set(ids("review"))
    assert not set(ids("development")).intersection(ids("review"))
def image_path(i):return DATA/"trainval"/"trainval_images"/(i+".jpg")
def annotation(i):
    tree=ET.parse(DATA/"trainval"/"trainval_annotations"/(i+".xml"))
    shape=tuple(int(tree.findtext("size/"+f)) for f in ("height","width"))
    boxes=[];labels=[]
    for obj in tree.findall("object"):
        x,y,r,b=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        boxes.append([x-1,y-1,r,b]);labels.append(NAMES.index(obj.findtext("name"))+1)
    return dict(shape=shape,boxes=np.array(boxes,dtype=np.float32).reshape(-1,4),labels=np.array(labels,dtype=np.int64))
def area512(boxes,shape):
    return (boxes[:,2:]-boxes[:,:2]).prod(1)*(512/max(shape))**2

def original_policy():
    if digest(ROOT/"迁移参数.json")!="f5a10f7381c8c3a7362b05a4d712fc1a6bdf4a2c058552c0e36efd0a7264cd34":
        raise RuntimeError("Transferred inference rules changed")
    return read(ROOT/"迁移参数.json")
def plan():
    return read(ROOT/"C0.json")
