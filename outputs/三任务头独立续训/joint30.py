"""Train all three E21 heads jointly for 30 rounds, with a frozen backbone."""

import argparse
import csv
import gc
import json
from pathlib import Path
import random

from run_heads import CHOICES, HEADS, METRICS, MODES, Study, cpu_state, id_sha, read, sha, store, write


ROUNDS = 30
PHYSICAL = 4
WORKERS = 2
PREVIOUS_SHA = '4c0560c2677791964460efb95d4a7e808e41120bfadd29560249d94bee8d453c'


def best_epoch(history, mode):
    return max((row for row in history if row['epoch'] > 0),
               key=lambda row: (row['scores'][mode]['mean'], -row['epoch']))


def csv_output(path, columns, rows):
    temp = path.with_suffix('.partial')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        output = csv.writer(stream)
        output.writerow(columns)
        output.writerows(rows)
    temp.replace(path)


def combine_scores(study, model, ledger=None, qa=False):
    model.eval()
    return study.scorer.score(model,None,study.data('validation'),study.cfg,combos=('none',),
                              modes=MODES,ledger=ledger,qa=qa)['none']


def main(args):
    study = Study(args)
    torch = study.torch
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    summary = out/'summary.json'
    assert sha(args.previous)==PREVIOUS_SHA, 'Expected the original completed eight-combination report'
    previous = read(args.previous)
    assert set(previous['validation'])==set(CHOICES)
    assert previous['provenance']['base']==study.provenance['base'] and previous['provenance']['rules']==study.provenance['rules']
    assert previous['provenance']['split']==study.provenance['split']
    if summary.is_file():
        print('JOINT30_COMPLETE',sha(summary),flush=True)
        return
    ds = study.data('train')
    model = study.model()
    opt = study.train.joint_optimizer_for(model)
    protocol = dict(provenance=study.provenance, joint_script_sha256=sha(Path(__file__)), previous=PREVIOUS_SHA,
                    rounds=ROUNDS, physical=PHYSICAL, workers=WORKERS, effective=8,
                    lr=5e-5, weight_decay=.01, clip=5., optimizer='AdamW', loss='classification+detection+segmentation',
                    optimizer_groups=1, selection='maximum joint mean on fixed validation, earliest tie',
                    train_ids_sha256=id_sha(ds.ids), validation_ids_sha256=id_sha(study.split['validation']))
    resume = out/'resume.pth'
    if resume.is_file():
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        assert saved['protocol']==protocol, 'Resume protocol does not match joint30'
        model.heads.load_state_dict(saved['heads'],strict=True)
        opt['joint'].load_state_dict(saved['optimizer'])
        torch.random.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        history = saved['history']
        del saved
        assert [x['epoch'] for x in history]==list(range(len(history)))
    else:
        baseline = combine_scores(study,model,ledger=out/'epoch0.jsonl.gz',qa=True)
        for mode in MODES:
            assert abs(baseline[mode]['mean']-previous['validation']['none'][mode]['mean']) < .002
        history = [dict(epoch=0,scores=baseline)]
        write(out/'history.json',history)
    print('JOINT30_START',len(history),ROUNDS,torch.cuda.get_device_name(),flush=True)
    for epoch in range(len(history),ROUNDS+1):
        print('EPOCH_START',epoch,flush=True)
        stats = study.train.train_epoch(model,ds,opt,HEADS,epoch,PHYSICAL,WORKERS,joint=True)
        assert stats['images']==1258 and stats['steps']==158
        study.verify_frozen(model)
        review = combine_scores(study,model)
        for mode in MODES:
            assert [review[mode]['recall'][k]['total'] for k in ('all','tiny','small_01_to_05')]==[676,53,122]
        record = json.loads(json.dumps(dict(epoch=epoch,stats=stats,scores=review),allow_nan=False))
        history.append(record)
        heads = cpu_state(model.heads)
        store(torch,out/'epochs'/f'{epoch:02d}.pth',dict(epoch=epoch,heads=heads,protocol=protocol))
        store(torch,resume,dict(protocol=protocol,heads=heads,optimizer=opt['joint'].state_dict(),history=history,
              torch_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()))
        write(out/'history.json',history)
        best = best_epoch(history,'joint')
        print('EPOCH_DONE',epoch,'native',round(review['native']['mean'],6),'joint',round(review['joint']['mean'],6),
              'joint_ap',round(review['joint']['map50'],6),'tiny',review['joint']['recall']['tiny']['hits'],
              'small',review['joint']['recall']['small_01_to_05']['hits'],'FP',review['joint']['FP'],
              'seconds',round(stats['seconds'],2),'best',best['epoch'],round(best['scores']['joint']['mean'],6),flush=True)
    assert len(history)==31
    joint = best_epoch(history,'joint')
    native = best_epoch(history,'native')
    chosen = joint['epoch']
    del opt,model
    gc.collect()
    torch.cuda.empty_cache()
    receipts = {}
    for tag,epoch in (('best_joint',chosen),('best_native',native['epoch']),('epoch30',30)):
        model = study.model()
        artifact = torch.load(out/'epochs'/f'{epoch:02d}.pth',map_location='cpu',weights_only=True)
        assert artifact['epoch']==epoch and artifact['protocol']==protocol
        model.heads.load_state_dict(artifact['heads'],strict=True)
        study.verify_frozen(model)
        path = out/f'{tag}.pth'
        store(torch,path,dict(model=cpu_state(model),epoch=epoch,config=study.cfg,protocol=protocol,
               joint_recipe=study.course.RULE))
        receipts[tag]=dict(epoch=epoch,filename=path.name,sha256=sha(path))
        del model,artifact
    # Cold-load only the full standalone checkpoint and reproduce the selected epoch.
    saved = torch.load(out/'best_joint.pth',map_location='cpu',weights_only=True)
    model = study.course.checked_model(saved['model'])
    study.verify_frozen(model)
    ledger = out/'best_joint_315.jsonl.gz'
    audited = combine_scores(study,model,ledger=ledger,qa=True)
    assert audited==joint['scores']==study.scorer.replay(ledger)['none']
    baseline = previous['validation']['none']
    old_all = previous['validation']['all_heads']
    delta = {m:{k:audited[m][k]-baseline[m][k] for k in METRICS} for m in MODES}
    grid = {**{k:previous['validation'][k] for k in CHOICES},'joint_training_best':audited}
    columns = ('配置','推理','分类 Macro-F1','检测 mAP50','分割 mIoU','综合分','极小框命中','小目标命中','检测误报')

    def cells(name, mode, row):
        return (name,mode,*(row[k] for k in METRICS),row['recall']['tiny']['hits'],
                row['recall']['small_01_to_05']['hits'],row['FP'])

    csv_output(out/'comparison.csv',columns,(cells(k,m,grid[k][m]) for k in grid for m in MODES))
    csv_output(out/'history.csv',('轮次',*columns[1:]),
               (cells(row['epoch'],m,row['scores'][m]) for row in history for m in MODES))
    output = dict(protocol=protocol,epochs=ROUNDS,train_images=len(ds),validation_images=315,
                  best_joint=joint,best_native=native,epoch30=history[-1],history=history,comparison=grid,
                  delta_vs_original=delta,delta_vs_independent_all_heads={m:audited[m]['mean']-old_all[m]['mean'] for m in MODES},
                  checkpoints=receipts,reload_verified=True,ledger_sha256=sha(ledger))
    write(summary,output)
    for title,row in (('BEST_JOINT',joint),('BEST_NATIVE',native),('LAST',history[-1])):
        for mode in MODES:
            score = row['scores'][mode]
            print(title,row['epoch'],mode,[round(score[k],6) for k in METRICS],score['TP'],score['FP'],
                  score['recall']['tiny']['hits'],score['recall']['small_01_to_05']['hits'],flush=True)
    print('ARTIFACTS',receipts,'LEDGER',output['ledger_sha256'],flush=True)
    print('JOINT30_COMPLETE',sha(summary),flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('base','split','dataset','out','previous'):
        ap.add_argument(f'--{name}',type=Path,required=True)
    main(ap.parse_args(namespace=argparse.Namespace(device=0,worker=None)))
