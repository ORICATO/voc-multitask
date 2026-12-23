from cases import *
from metrics import pairs
import shutil
items=read(T/'cases.json')
flags=read(T/'focus.json')
packs=[ROOT/'validation/predictions.zip',ROOT.parent/'E27CR_训练与验证集迭代/评估/验证集315预测.zip',T/'native.zip',Path('outputs/E21_三组迁移实验/验证集预测/C_验证集315.zip')]
archives=[zipfile.ZipFile(f) for f in packs]
def b64(b):return base64.b64encode(b).decode('ascii')
def encode(m):
    a=m.ravel()
    breaks=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,len(a)]
    starts=breaks[:-1];ln=np.diff(breaks)
    # top byte = class ID, lower 24 bits = run length
    packed=(a[starts].astype(np.uint32)<<24)|ln.astype(np.uint32)
    assert np.array_equal(np.repeat(packed>>24,packed&0xffffff),a)
    return b64(packed.astype('<u4').tobytes())
for r in items:
    key=r['id'];photo,ann,m=paths(key)
    r['img']=b64(photo.read_bytes())
    with Image.open(m) as im:mask=np.array(im)
    r['gtmask']=encode(mask)
    for k,z in enumerate(archives):
        with Image.open(io.BytesIO(z.read(f'predictions/segmentation/{key}.png'))) as im:b=np.array(im)
        assert b.shape==mask.shape
        r['models'][k]['mask']=encode(b)
data=dict(names=CN,info=read(D/'复核记录.json')['models'],examples=flags,rows=items)
(T/'records.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
print('MB',(T/'records.json').stat().st_size/1e6)
shutil.copyfile(T/'native.zip',D/'基础三头_验证315.zip')
shutil.copyfile(T/'native.json',D/'基础三头核验.json')
shutil.copyfile(T/'native.py',D/'导出基础三头.py')
shutil.copyfile(T/'cases.py',D/'逐图统计.py')
