"""复核本地两份课程数据、起始权重和参数量。仅检查，不训练。"""
from pathlib import Path
import hashlib
import random
import sys
import zipfile
import csv

from compare import OUT, OLD, NEW, ROOT, E21, get_e21, sha, read, save, outer, torch
from safetensors.torch import load as read_safetensors
from network import Joint
from backbone import Backbone, TIMM_SHA
from protocol import DATA
from train import statehash
import backbone

def counts(model, parts):
    result={p:sum(t.numel() for name,t in model.named_parameters() if name.startswith(p+'.')) for p in parts}
    result['total']=sum(t.numel() for t in model.parameters())
    result['outside_backbone']=result['total']-result['backbone']
    return result


def main(course):
    torch.set_num_threads(4)
    original=course/'VOCdataset'
    ids=sorted((original/'split_trainval.txt').read_text('utf-8-sig').split())
    random.Random(42).shuffle(ids)
    train,val=outer()
    assert ids==train+val and len(train)==1258
    cloud=course/'第21轮 Cloud Studio 验证'
    assert val==(cloud/'val_ids.txt').read_text('utf-8-sig').split()
    for part,seq in [('train',train),('validation',val)]:
        assert seq==(OLD/f'{part}_ids.txt').read_text('utf-8-sig').split()
    log=course/'基线（不包括权重）/results/baseline_metrics.csv'
    with log.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==50 and max(rows,key=lambda a:float(a['mean']))['epoch']=='21'
    checks={}
    for kind,suffix in [('images','.jpg'),('annotations','.xml'),('segmentations','.png')]:
        files=[Path('trainval',f'trainval_{kind}',i+suffix) for i in ids]
        same=[sha(DATA/i)==sha(original/i) for i in files]
        assert all(same)
        checks[kind]=[sum(same[:len(train)]),sum(same[len(train):])]
    labels=[p.relative_to(DATA) for p in DATA.glob('trainval/trainval_classification/*_trainval.txt')]
    assert len(labels)==20 and all(sha(DATA/i)==sha(original/i) for i in labels)
    checks['same_class_files']=len(labels)
    with zipfile.ZipFile(course/'weights.zip') as z:
        archive=z.read('weights/model.safetensors')
        assert hashlib.sha256(archive).hexdigest()==TIMM_SHA
        with z.open('weights/best_epoch21_model.pth') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==sha(E21)
    ref=read_safetensors(archive)
    backbone.WORK=NEW.parents[1]/'复现数据/预训练权重'
    b=Backbone(pretrain=True)
    assert statehash(b)==read(NEW/'experiments/training/Full/config.json')['backbone_state']
    n=sum(torch.equal(ref[k],v) for k,v in b.state_dict().items())
    assert n==len(b.state_dict())==376
    checks['same_init_tensors']=n
    del b,ref,archive
    old=get_e21().cpu()
    new=Joint(pretrain=False)
    checks['E21']=counts(old,['backbone','heads.classification','heads.detection','heads.segmentation'])
    checks['VOC1214_native']=counts(new,['backbone','norms','cls','det','seg'])
    full=ROOT/'tmp/voc1214/Full'
    assert sha(full/'ema_30.pt')==read(full/'regions/config.json')['init']
    new.load_state_dict(torch.load(full/'ema_30.pt',weights_only=True,map_location='cpu'),strict=True)
    a,c=old.backbone.state_dict(),new.backbone.state_dict()
    assert a.keys()==c.keys()
    checks['same_trained_tensors']=sum(torch.equal(v,c[k]) for k,v in a.items())
    print(checks)
    save(OUT/'audit.json',checks)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业')
