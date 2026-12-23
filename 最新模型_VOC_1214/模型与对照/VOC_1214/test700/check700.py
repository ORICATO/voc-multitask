"""Validate the on-disk export with the three supplied course checkers, without loading test labels."""
import csv, io, contextlib, runpy, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT/'src'))
from protocol import DATA, NAMES, read, save, sha, outer, paths
from exports import read_export
def check(folder):
    assert __debug__
    log=read(folder/'manifest.json')
    idsfile=DATA/'split_test.txt'
    assert sha(idsfile)==log['split'] and sha(folder/'predictions.zip')==log['package_sha256']
    assert sha(folder/'raw.npz')==log['raw_sha256'] and sha(folder/'image_checksums.csv')==log['input_manifest']
    assert sha(PROJECT/'model/VOC_ConvNeXtV2_Base.pth')==log['weight']
    assert sha(PROJECT/'recipe/policy.json')==log['policy'] and sha(PROJECT/'recipe/locked.json')==log['recipe']
    assert log['weight']==read(PROJECT/'validation/verified.json')['weight']
    ids=idsfile.read_text('utf-8-sig').split()
    assert len(set(ids))==len(ids)==700==log['backbone_calls']==log['backbone_images']
    with (folder/'image_checksums.csv').open(encoding='utf-8-sig') as file:entries=list(csv.DictReader(file))
    assert [r['id'] for r in entries]==ids
    shapes=[(int(r['height']),int(r['width'])) for r in entries]
    pixels={r['rgb_sha256'] for r in entries}
    train,val=outer()
    assert not set(ids)&set(train+val)
    with (PROJECT/'splits/train_audit.csv').open(encoding='utf-8-sig') as f: train_hashes={r['rgb_sha256'] for r in csv.DictReader(f)}
    val_hashes=set()
    for sid in val:
        with Image.open(paths(sid)[0]) as im:
            val_hashes.add(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
    pred=folder/'predictions'
    cls,det,masks=read_export(folder/'predictions.zip',ids,shapes)
    with np.load(folder/'raw.npz',allow_pickle=False) as data:
        assert data['ids'].tolist()==ids and np.array_equal(data['shapes'],shapes)
        assert np.array_equal(cls,data['probs']>=log['threshold'])
    with zipfile.ZipFile(folder/'predictions.zip') as pkg:
        allowed={f'predictions/classification/{c}_predictions.txt' for c in NAMES}
        allowed.update(f'predictions/detection/{i}.xml' for i in ids)
        allowed.update(f'predictions/segmentation/{i}.png' for i in ids)
        assert pkg.testzip() is None and set(pkg.namelist())==allowed and len(pkg.namelist())==1420
        if not pred.exists():pkg.extractall(folder)
        assert {f.relative_to(folder).as_posix() for f in pred.rglob('*') if f.is_file()}==allowed
        assert all((folder/n).read_bytes()==pkg.read(n) for n in allowed)
    output=io.StringIO();checks={}
    with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
        cls_checker=runpy.run_path(str(DATA/'check_predictions.py'))['check']
        cls_checker.__globals__.update(PRED_DIR=str(pred/'classification'),SPLIT_TEST=str(idsfile))
        checks['classification']=bool(cls_checker())
        for task in ('detection','segmentation'):
            mod=runpy.run_path(str(DATA/f'check_{task}_predictions.py'))
            checks[task]=mod['main'](['--data-root',str(DATA),'--pred-dir',str(pred/task)])==0
    (folder/'format_checks.txt').write_text(output.getvalue(),encoding='utf-8')
    print(output.getvalue()[-1800:])
    assert all(checks.values()),checks
    record=dict(sha256=log['package_sha256'],files=len(allowed),checks=checks,exact_readback=True,unique_rgb=len(pixels),
                overlap_train_rgb=len(pixels&train_hashes),overlap_validation_rgb=len(pixels&val_hashes),images=700,
                scripts={n.name:sha(n) for n in DATA.glob('check*predictions.py')})
    save(folder/'format_checks.json',record)
    print(record)
if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
