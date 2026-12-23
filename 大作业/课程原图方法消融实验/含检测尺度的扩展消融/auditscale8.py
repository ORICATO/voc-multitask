"""Extend the verified four-rule, three-weight matrix with a frozen FCOS-scale edit.

Usage: py -3.12 auditscale8.py <scale8-results.zip> <new-result-directory> [--project <course-root>]
Uses the existing audit8.py from the adjacent published core experiment.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

DEFAULT_PROJECT=Path("大作业")
TAGS=("original", "backbone", "bias", "seg", "plant", "backbone_seg", "bias_seg", "combined")


def matrix_key(row):
    return row['split'],row['weight'],row['inference']


def read_core(a,core):
    verification=a.load(core/'verification.json')
    assert verification['cells_per_split']==128 and verification['records']==384
    assert verification['matrix_sha256']==a.sha(core/'matrix_128.csv')
    grid=a.load(core/'matrix_128.json')
    with (core/'matrix_128.csv').open(encoding='utf-8-sig',newline='') as f:
        csv_rows=list(csv.DictReader(f))
    assert all({k:str(v) for k,v in row.items()}==csvrow for row,csvrow in zip(grid,csv_rows,strict=True))
    assert len({matrix_key(r) for r in grid})==len(grid)==384
    return grid,verification


def make_row(a,tag,s,n,bits,sc):
    c5,pb,sb=a.WEIGHTS[tag]
    r=dict(split=s,n=n,weight=tag,c5_weight=c5,plant_bias=pb,seg_bias=sb,plant_assist=bits[0],
           other_class_fusion=bits[1],det_rerank=bits[2],seg_fusion=bits[3],inference=''.join(map(str,bits)),evidence='scale8_cloud')
    r.update((k+'_100',sc[k]*100.) for k in a.METRICS)
    pl=sc['plant'];r.update(plant_tp=pl['tp'],plant_fp=pl['fp'],plant_fn=pl['fn'],small_plant_tp=pl['small_tp'],small_plant_n=pl['small_n'],det_scale=1)
    return r


def summarize(a,rows):
    summary={}
    for group in ('dev','hold','all'):
        subset=[r for r in rows if r['split']==group]
        top=max(r['mean_100'] for r in subset)
        top_rows=[r for r in subset if abs(r['mean_100']-top)<1e-10]
        summary[group]={'highest_observed_percent':top,'attaining_configurations':top_rows}
    return summary


def audit(project,stage,a,core):
    sys.path.insert(0,str(project/'基线（不包括权重）/_train'))
    from metrics import detection_map
    supplement=core.parent/'任务头候选消融'
    old_six=project/'三任务综合优化_单次前向/权重编程消融实验'
    old_seven=project/'跨类别权重编程实验/分割头编辑'
    grid,oldsig=read_core(a,core)
    old={matrix_key(r):r for r in grid}
    for r in grid:r['det_scale']=0
    out=stage/'output'
    proto=a.load(out/'protocol.json');summary=a.check_manifest(stage)
    p0=a.load(core/'output/protocol.json')
    assert proto['dev_ids']==p0['dev_ids'] and proto['hold_ids']==p0['hold_ids']
    order=proto['official_order'];assert order==p0['official_order']==summary['official_order']
    assert len(order)==len(set(order))==315 and len(proto['dev_ids'])==157 and len(proto['hold_ids'])==158
    assert set(order)==set(proto['dev_ids']+proto['hold_ids'])
    assert summary['protocol_sha256']==a.sha(out/'protocol.json') and set(summary['scores'])==set(TAGS)
    signed=a.load(supplement/'output/summary.json')['scores']['a_single_det_scales']
    scale_hash=a.sha(supplement/'output/patches.pt');assert scale_hash=='8ea5d0e5e556f9a19a8149c13e5c191c9123eb2bcafd9017c41ae2c0047720db'
    check_protocol(a,proto,core,stage,supplement,p0,scale_hash)
    log=(stage/'cloud.log').read_text(encoding='utf-8').splitlines()
    recorded=[l for l in log if l.startswith('FORWARD ')]
    expected=[]
    for tag in TAGS:
        for s in a.SPLITS:
            total=len(proto[s+'_ids']);key=tag+'_'+s
            batches=[min(8,total-i) for i in range(0,total,8)]
            assert batches==summary['forward_batch_sizes'][key]
            expected.extend(f'FORWARD {key} {i} {n}' for i,n in enumerate(np.cumsum(batches),1))
    assert len(expected)==320 and recorded==expected and any(l.startswith('SCALE8_DONE') for l in log)
    masks={}
    for iid in order:
        with Image.open(project/'VOCdataset/trainval/trainval_segmentations'/(iid+'.png')) as im:
            pixels=np.asarray(im).ravel()
        masks[iid]=np.bincount(pixels[pixels!=255],minlength=21)
    details={};raw_exact={'class_probabilities':0,'seg':0};sources={}
    for tag in TAGS:
        prefix=a.STORED.get(tag,tag)
        prior=old_six if tag in ('original','plant') else old_seven if tag=='seg' else core
        partitions={};details[tag]={}
        for s in a.SPLITS:
            name=f'{tag}_{s}.jsonl';path=out/name;prevpath=prior/'output'/f'{prefix}_{s}.jsonl'
            baseline=[json.loads(line) for line in prevpath.read_bytes().splitlines()]
            assert a.sha(prevpath)==a.load(prior/'output/summary.json')['artifacts'][prevpath.name]
            rr=[a.prepare_row(json.loads(line),masks) for line in path.read_bytes().splitlines()]
            assert [r['id'] for r in rr]==[r['id'] for r in baseline]==proto[s+'_ids']
            sources[name]=a.sha(path)
            for r,b in zip(rr,baseline,strict=True):
                assert all(r[k]==b[k] for k in ('id','class_labels','small','gt_boxes','gt_classes'))
                assert r['class_probabilities']==b['class_probabilities']
                assert r['seg']['identity']==b['seg']['identity']
                raw_exact['class_probabilities']+=1;raw_exact['seg']+=1
            partitions[s]=rr
        index={r['id']:r for rr in partitions.values() for r in rr};partitions['all']=[index[k] for k in order]
        for s,rr in partitions.items():
            parts=a.components(rr,detection_map);details[tag][s]=parts
            for name,bits in a.RECIPE.items():
                actual=a.get_score(parts,bits,len(rr))
                a.equal(actual,summary['scores'][tag][s][name],f'{tag} {s} {name}')
                if tag=='original':a.equal(actual,signed[s][name],f'FCOS-only historical {s} {name}')
            for bits in itertools.product((0,1),repeat=4):
                sc=a.get_score(parts,bits,len(rr));row=make_row(a,tag,s,len(rr),bits,sc);ref=old[matrix_key(row)]
                assert set(row)==set(ref)
                grid.append(row)
    assert len(grid)==len({(*matrix_key(r),r['det_scale']) for r in grid})==768
    main=[r for r in grid if r['weight'] in ('original','seg','plant','combined') and r['inference'] in ('0000','1111')]
    assert len(main)==48
    a.write_csv(stage/'matrix_256.csv',grid);a.write_csv(stage/'main_16.csv',main)
    a.write_json(stage/'matrix_256.json',grid);a.write_json(stage/'scale_on_components.json',details)
    paired=[]
    for r in grid:
        if r['det_scale']:
            base=old[matrix_key(r)]; item={k:r[k] for k in ('split','weight','inference')}
            item.update((m+'_difference_pp',r[m+'_100']-base[m+'_100']) for m in a.METRICS)
            paired.append(item)
    a.write_csv(stage/'fcos_paired_effects.csv',paired)
    a.write_json(stage/'highest_observed.json',summarize(a,grid))
    return dict(cells_per_split=256,rows=len(grid),n_fresh_evaluation_batches=len(expected),main_rows=len(main),
        n_scale_on_rows=len(paired),split_counts={'dev':157,'hold':158,'all':315},source_hashes=sources,
        fixed_scale_source_sha256=scale_hash,old_matrix_sha256=oldsig['matrix_sha256'],matrix_sha256=a.sha(stage/'matrix_256.csv'),
        independently_reproduced_historical_fcos_only=True, unchanged_raw_outputs_by_checkpoint_and_image=raw_exact)


def check_protocol(a,proto,core,stage,supplement,p0,scale_hash):
    # The source runner emits content-based references to its frozen inputs.
    assert proto['recipes']==p0['recipes']
    assert proto['base_sha256']==p0['base_sha256'] and proto['plant_sha256']==p0['plant_sha256']
    assert proto['joint_sha256']==p0['joint_sha256'] and proto['patch_sha256']==p0['patch_sha256']
    assert proto['source_sha256']['scale8.py']==a.sha(stage/'scale8.py')
    assert proto['source_sha256']['overall_rules.py']==p0['source_sha256']['overall_rules.py']
    assert proto['scale_bank_sha256']==scale_hash and proto['scale_name']=='a_single_det_scales' and proto['scale_parameter']=='heads.detection.scales'
    assert proto['matrix_protocol_sha256']==a.sha(core/'output/protocol.json') and proto['all_cells_scale'] is True
    assert proto['settings']==p0['settings'] and proto['split_sha256']==p0['split_sha256']
    assert proto['cases']=={w:[name for bit,name in zip(a.WEIGHTS[w],('C5','plant_bias','seg')) if bit] for w in TAGS}
    for key in ('overall5.py','ablation6.py','run8.py'):
        assert proto['source_sha256'][key]==p0['source_sha256'][key]
    base,delta,end=(np.asarray(proto[key],dtype=np.float32) for key in ('original_scales','scale_delta','edited_scales'))
    assert base.shape==delta.shape==end.shape==(5,) and (delta!=0).all() and np.array_equal(base+delta,end)
    import torch
    bank=torch.load(supplement/'output/patches.pt',weights_only=True,map_location='cpu')
    frozen=bank['a_single_det_scales'];assert set(frozen)=={proto['scale_parameter']}
    assert np.array_equal(delta,frozen[proto['scale_parameter']].numpy())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path);parser.add_argument('destination',type=Path)
    parser.add_argument('--project',type=Path,default=DEFAULT_PROJECT);args=parser.parse_args()
    project=args.project;core=project/'课程原图方法消融实验/核心消融矩阵'
    sys.path.insert(0,str(core));import audit8 as a
    files={'scale8.py','cloud.log','launch.sh','output/protocol.json','output/summary.json'}
    files.update('output/'+w+'_'+s+'.jsonl' for w in TAGS for s in a.SPLITS)
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='scale8_',dir=args.destination.parent) as tmp:
        stage=Path(tmp)/'evidence'
        with zipfile.ZipFile(args.archive) as z:
            assert set(z.namelist())==files and len(z.namelist())==len(files) and z.testzip() is None
            z.extractall(stage)
        result=audit(project,stage,a,core);result['archive_sha256']=a.sha(args.archive)
        a.write_json(stage/'verification.json',result);shutil.copyfile(__file__,stage/'auditscale8.py')
        if args.destination.exists():
            for f in stage.rglob('*'):
                if f.is_file():assert a.sha(args.destination/f.relative_to(stage))==a.sha(f),f
        else:stage.rename(args.destination)
    print(json.dumps({k:result[k] for k in ('cells_per_split','rows','main_rows','n_fresh_evaluation_batches','matrix_sha256')}))


if __name__=='__main__':main()
