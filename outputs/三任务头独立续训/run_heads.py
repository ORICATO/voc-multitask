"""E21 independent truth continuation and paired native/joint qualification."""

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time


HEADS = ('classification', 'detection', 'segmentation')
SHORT = ('cls', 'det', 'seg')
CHOICES = {'none':(0,0,0), 'cls':(1,0,0), 'det':(0,1,0), 'seg':(0,0,1),
           'cls_det':(1,1,0), 'cls_seg':(1,0,1), 'det_seg':(0,1,1), 'all_heads':(1,1,1)}
MODES = ('native', 'joint')
METRICS = ('macro_f1', 'map50', 'miou', 'mean')
BASE_SHA = '0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f'
SPLIT_SHA = 'c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d'
RULE_SHA = '3192a2bc16c070169043315bafa2cb6a1f49fb918d44d3ec795f0fc3c3ab625b'
VALIDATION_SHA = '19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def id_sha(ids):
    return hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def jsonify(x):
    if isinstance(x, (str, bool, int, float)) or x is None:
        return x
    return x.item()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, default=jsonify, indent=2), encoding='utf-8')
    temp.replace(path)


def store(torch, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    torch.save(value, temp)
    temp.replace(path)


def choose_epochs(scores):
    return {h: max(range(1, 7), key=lambda e: (scores[h][e], -e)) for h in HEADS}


def lock_candidate(grid):
    cells = [(key, mode) for key in CHOICES if key != 'none' for mode in MODES]
    combo, mode = max(cells, key=lambda x: (grid[x[0]][x[1]]['mean'], -sum(CHOICES[x[0]]),
                                           x[1] == 'joint', -list(CHOICES).index(x[0])))
    return dict(combo=combo, mode=mode)


def contrast_grid(grid):
    indexed = {flags: grid[name] for name, flags in CHOICES.items()}
    effects, interactions = {}, {}

    def contrast(mode, columns):
        sums = dict.fromkeys(METRICS, 0.)
        for signs in indexed:
            factor = math.prod(1 if signs[i] else -1 for i in columns) / (2 ** (3-len(columns)))
            for metric in METRICS:
                sums[metric] += factor * indexed[signs][mode][metric]
        return sums

    for mode in MODES:
        effects[mode] = {name: contrast(mode, (i,)) for i, name in enumerate(SHORT)}
        interactions[mode] = {f'{SHORT[i]}_{SHORT[j]}': contrast(mode, (i, j))
                              for i, j in ((0,1),(0,2),(1,2))}
    return dict(head_effects=effects, interactions=interactions,
                joint_minus_native={n: {m: grid[n]['joint'][m]-grid[n]['native'][m] for m in METRICS} for n in CHOICES})


def export_matrix(path, grid):
    temp = path.with_suffix('.partial')
    with temp.open('w',newline='',encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(('组合','推理','分类 Macro-F1','检测 mAP50','分割 mIoU','综合分','极小框命中','小目标命中','检测误报'))
        for combo in CHOICES:
            for mode in MODES:
                row = grid[combo][mode]
                writer.writerow((combo,mode,*(row[k] for k in METRICS),row['recall']['tiny']['hits'],
                                 row['recall']['small_01_to_05']['hits'],row['FP']))
    temp.replace(path)


def cpu_state(module):
    return {name: t.detach().cpu().clone() for name, t in module.state_dict().items()}


class Study:
    def __init__(self, args):
        import torch
        import run_wsp as course
        import train_heads
        import score_heads

        self.args = args
        self.torch, self.course, self.train, self.scorer = torch, course, train_heads, score_heads
        torch.cuda.set_device(args.device)
        torch.set_num_threads(2 if args.worker else 4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        assert sha(args.base) == BASE_SHA and sha(args.split) == SPLIT_SHA
        assert sha(course.RULE_PATH / 'overall_rules.py') == RULE_SHA
        self.split = read(args.split)
        train, pilot, dev, val = (self.split[k] for k in ('train','teacher_train','teacher_dev','validation'))
        assert tuple(map(len, (train, pilot, dev, val))) == (1258,1058,200,315)
        assert len(set(train + val)) == 1573 and len(set(pilot + dev)) == 1258
        assert set(pilot + dev) == set(train) and id_sha(val) == VALIDATION_SHA
        self.checkpoint = course.load_checkpoint(args.base)
        assert self.checkpoint['epoch'] + 1 == 21, "Expected the original epoch-21 checkpoint (zero-based epoch field)"
        self.cfg = self.checkpoint['args']
        assert [self.cfg[k] for k in ('canvas','class_threshold','score_threshold','nms_iou')] == [512,.5,.05,.6]
        self.out = args.out
        here = Path(__file__).parent
        self.provenance = dict(base=BASE_SHA, split=SPLIT_SHA, rules=RULE_SHA, seed=42,
                               effective_batch=8, precision='FP32', torch=str(torch.__version__),
                               sources={n: sha(here/n) for n in ('run_heads.py','train_heads.py','score_heads.py','profile_heads.py')})

    def model(self):
        random.seed(42)
        self.torch.manual_seed(42)
        self.torch.cuda.manual_seed_all(42)
        return self.course.checked_model(self.checkpoint['model'])

    def data(self, key):
        return self.course.VOCMultiTask(self.args.dataset, self.split[key], False, canvas=512, with_original=True)

    def verify_frozen(self, model):
        for name, tensor in model.backbone.state_dict().items():
            assert self.torch.equal(tensor.detach().cpu(), self.checkpoint['model'][f'backbone.{name}']), name

    def native(self, model, active):
        model.eval()
        return {key:float(v) for key,v in self.scorer.native_head_metrics(model,self.data('teacher_dev'),self.cfg,active).items()}

    def trace(self, physical):
        torch = self.torch
        data = self.data('teacher_train')

        def capture(active):
            model = self.model()
            opts = self.train.optimizers_for(model, active)
            return self.train.train_epoch(model, data, opts, active, 1, physical, 0, steps=1, trace=True)

        jointly = capture(HEADS)
        for name in HEADS:
            alone = capture((name,))
            assert alone['order_sha256'] == jointly['order_sha256']
            new, ref = (row['trace'][name] for row in (jointly, alone))
            torch.testing.assert_close(new['loss'], ref['loss'], atol=1e-6, rtol=1e-5)
            for block in ('grads','parameters'):
                assert new[block].keys() == ref[block].keys()
                for key in new[block]:
                    a,b = new[block][key],ref[block][key]
                    if a is None or b is None:
                        assert a is b, (name,block,key)
                    else:
                        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        print('FIRST_STEP_PARITY', physical, jointly['order_sha256'], flush=True)

    def fit(self, active, limit, phase, physical, workers):
        path = self.out / phase / '+'.join(active)
        resume = path / 'resume.pth'
        model = self.model()
        opts = self.train.optimizers_for(model, active)
        ds = self.data('teacher_train' if phase == 'pilot' else 'train')
        protocol = dict(provenance=self.provenance, active=list(active), limit=limit, phase=phase,
                        physical=physical, workers=workers, train_ids_sha256=id_sha(ds.ids))
        history = []
        if resume.is_file():
            saved = self.torch.load(resume, map_location='cpu', weights_only=True)
            assert saved['protocol'] == protocol, f'Incompatible resume file {resume}'
            for h in active:
                getattr(model.heads, h).load_state_dict(saved['heads'][h], strict=True)
                opts[h].load_state_dict(saved['optimizers'][h])
            self.torch.random.set_rng_state(saved['rng'])
            self.torch.cuda.set_rng_state(saved['cuda_rng'])
            random.setstate(saved['python_rng'])
            history = saved['history']
            del saved
        for epoch in range(len(history)+1, max(limit.values())+1):
            live = tuple(h for h in active if epoch <= limit[h])
            inactive = {h:cpu_state(getattr(model.heads,h)) for h in HEADS if h not in live}
            print('EPOCH_START',phase,','.join(live),epoch,flush=True)
            stats = self.train.train_epoch(model, ds, opts, live, epoch, physical, workers)
            assert stats['images'] == len(ds) and stats['steps'] == math.ceil(len(ds)/8)
            self.verify_frozen(model)
            for h, frozen in inactive.items():
                current = getattr(model.heads,h).state_dict()
                assert all(self.torch.equal(current[k].cpu(), v) for k,v in frozen.items()), h
            native = self.native(model,live) if phase == 'pilot' else {}
            self.torch.cuda.empty_cache()
            states = {h:cpu_state(getattr(model.heads,h)) for h in active}
            for h in live:
                checkpoint = path/f'{h}_{epoch}.pth'
                store(self.torch, checkpoint, dict(head=h, epoch=epoch, protocol=protocol, state=states[h]))
            record = json.loads(json.dumps(dict(epoch=epoch, active=live, native=native, stats=stats), default=jsonify, allow_nan=False))
            history.append(record)
            store(self.torch, resume, dict(protocol=protocol, heads=states, history=history,
                  optimizers={h:opts[h].state_dict() for h in active}, rng=self.torch.random.get_rng_state(),
                  cuda_rng=self.torch.cuda.get_rng_state(), python_rng=random.getstate()))
            write(path/'history.json', history)
            print('EPOCH_DONE',phase,','.join(live),epoch,round(stats['seconds'],3),native,flush=True)
        self.verify_frozen(model)
        write(path/'history.json',history)

    def command(self):
        return [sys.executable,'-u',str(Path(__file__).resolve()),
                *[v for k in ('base','split','dataset','out') for v in (f'--{k}',str(getattr(self.args,k)))]]

    def run_phase(self, phase, limit, config):
        if config['mode'] == 'shared':
            self.fit(HEADS,limit,phase,config['physical'],config['workers'])
            self.torch.cuda.empty_cache()
            return
        slots = list(config['devices'])[:config['parallel']]
        assert slots
        queue = list(config.get('order',HEADS))
        assert sorted(queue)==sorted(HEADS)
        running = {}
        try:
            while queue or running:
                for slot in list(slots):
                    if not queue:
                        break
                    arm = queue.pop(0)
                    argv = self.command() + ['--worker','fit','--phase',phase,'--active',arm,'--limit',json.dumps(limit),
                            '--physical',str(config['physical']),'--workers',str(config['workers']),'--device',str(slot)]
                    child = subprocess.Popen(argv)
                    running[child] = (slot,arm)
                    slots.remove(slot)
                for child in list(running):
                    if child.poll() is not None:
                        slot,arm = running.pop(child)
                        if child.returncode:
                            raise RuntimeError(f'{phase} {arm} exit {child.returncode}')
                        slots.append(slot)
                if running:
                    time.sleep(.5)
        finally:
            for child in running:
                child.terminate()
            for child in running:
                child.wait()

    def group(self, head, config):
        return '+'.join(HEADS) if config['mode'] == 'shared' else head

    def restore_heads(self, phase, epochs, config):
        edited = self.course.MultiTaskHeads().cuda().float().eval()
        receipts = {}
        for h,e in epochs.items():
            src = self.out/phase/self.group(h,config)/f'{h}_{e}.pth'
            data = self.torch.load(src, map_location='cpu', weights_only=True)
            assert data['epoch']==e and data['head']==h and data['protocol']['provenance']==self.provenance
            getattr(edited,h).load_state_dict(data['state'], strict=True)
            receipts[h] = dict(epoch=e, filename=str(src.relative_to(self.out)), sha256=sha(src))
        return edited, receipts

    def score_phase(self, model, edited, key, tag):
        record = self.out/f'{tag}.json'
        ledger = self.out/f'{tag}.jsonl.gz'
        if record.is_file():
            data = read(record)
            assert data['sha256']==sha(ledger) and data['ids_sha256']==id_sha(self.split[key])
            return data['scores']
        scores = self.scorer.score(model,edited,self.data(key),self.cfg,ledger=ledger,qa=True)
        export_matrix(self.out/f'{tag}.csv',scores)
        write(record,dict(scores=scores,sha256=sha(ledger),ids_sha256=id_sha(self.split[key])))
        return scores

    def persist(self, model, edited, winner, full, epochs):
        torch = self.torch
        cfg = {'canvas':512,'class_threshold':.5,'score_threshold':.05,'nms_iou':.6,
               'mode':winner['mode'],'joint_recipe':self.course.RULE,'heads':winner['combo']}
        for flag, name in zip(CHOICES[winner['combo']],HEADS,strict=True):
            if flag:
                getattr(model.heads,name).load_state_dict(getattr(edited,name).state_dict(),strict=True)
        self.verify_frozen(model)
        weight = self.out/'selected_model.pth'
        store(torch,weight,dict(model=cpu_state(model),config=cfg,epochs=epochs,start_sha256=BASE_SHA))
        write(self.out/'inference_config.json',cfg)
        del edited
        saved = torch.load(weight,map_location='cpu',weights_only=True)
        restored = self.course.checked_model(saved['model'])
        got = self.scorer.score(restored,None,self.data('validation'),self.cfg,ledger=self.out/'reload.jsonl.gz',
                                combos=('none',),modes=(winner['mode'],))['none'][winner['mode']]
        compare = full[winner['combo']][winner['mode']]
        for key in (*METRICS,'TP','FP','FN'):
            assert abs(got[key]-compare[key]) < 1e-8, (key,got[key],compare[key])
        assert got['recall']==compare['recall']
        left = self.scorer.iter_rows(self.out/'validation.jsonl.gz',winner['combo'],winner['mode'])
        right = self.scorer.iter_rows(self.out/'reload.jsonl.gz','none',winner['mode'])
        n = 0
        for original,replayed in zip(left,right,strict=True):
            assert original==replayed, original['id']
            n += 1
        assert n==315
        receipt = dict(path=weight.name,sha256=sha(weight),images=n,mode=winner['mode'],
                       replay_ledger_sha256=sha(self.out/'reload.jsonl.gz'),selected_cell=winner)
        write(self.out/'reload_verified.json',receipt)
        return receipt

    def run(self):
        if (self.out/'summary.json').is_file():
            print('STUDY_COMPLETE',sha(self.out/'summary.json'),flush=True)
            return
        import profile_heads

        profile_path = self.out/'profile.json'
        profile = read(profile_path) if profile_path.is_file() else profile_heads.profile(self.command(),self.out)
        config = profile['chosen']
        if config['mode']=='shared':
            self.torch.cuda.set_device(config['devices'][0])
        print('PROFILE_LOCKED',config,flush=True)
        proof = self.out/'first_step_verified.json'
        if not proof.is_file():
            self.trace(config['physical'])
            write(proof,dict(physical=config['physical'],provenance=self.provenance,passed=True))
        baseline_path = self.out/'dev_epoch0.json'
        if not baseline_path.is_file():
            write(baseline_path,self.native(self.model(),HEADS))
        self.torch.cuda.empty_cache()
        self.run_phase('pilot',dict.fromkeys(HEADS,6),config)
        histories = {}
        for h in HEADS:
            data = read(self.out/'pilot'/self.group(h,config)/'history.json')
            histories[h] = {0:read(baseline_path)[h], **{r['epoch']:r['native'][h] for r in data}}
        epochs = choose_epochs(histories)
        print('HEAD_EPOCHS',epochs,flush=True)
        model = self.model()
        edited, pilot_weights = self.restore_heads('pilot',epochs,config)
        dev = self.score_phase(model,edited,'teacher_dev','development')
        winner = lock_candidate(dev)
        lock = dict(epochs=epochs,candidate=winner,history=histories,pilot_weights=pilot_weights,
                    selection='maximize development composite over nonbaseline combinations',provenance=self.provenance)
        lock_path = self.out/'selection.json'
        if lock_path.is_file():
            assert read(lock_path)==json.loads(json.dumps(lock,default=jsonify))
        else:
            write(lock_path,lock)
        print('COMBINATION_LOCKED',winner,dev[winner['combo']][winner['mode']]['mean'],flush=True)
        del model,edited
        self.torch.cuda.empty_cache()
        self.run_phase('refit',epochs,config)
        model = self.model()
        edited, final_weights = self.restore_heads('refit',epochs,config)
        scores = self.score_phase(model,edited,'validation','validation')
        for mode,expected in (('native',82.8830),('joint',85.2261)):
            assert abs(scores['none'][mode]['mean']-expected) < .002
        analysis = contrast_grid(scores)
        for delta in analysis['interactions']['native'].values():
            assert max(abs(v) for v in delta.values())<1.e-8, delta
        reload_receipt = self.persist(model,edited,winner,scores,epochs)
        final = scores[winner['combo']][winner['mode']]['mean']
        delta = final-scores['none']['joint']['mean']
        summary = dict(selection=winner,epochs=epochs,profile=config,development=dev,validation=scores,
                       contrasts=analysis,heads=final_weights,reload=reload_receipt,candidate_delta_pp=delta,
                       accepted=bool(delta>=.10-1e-10),prior_best=85.70723470862816,
                       validation_ledger_sha256=sha(self.out/'validation.jsonl.gz'),provenance=self.provenance)
        path = self.out/'summary.json'
        write(path,summary)
        for c in CHOICES:
            for mode in MODES:
                row = scores[c][mode]
                print('RESULT',c,mode,[round(row[k],6) for k in METRICS],row['recall']['tiny']['hits'],
                      row['recall']['small_01_to_05']['hits'],row['FP'],flush=True)
        print('RELOAD_VERIFIED',reload_receipt,flush=True)
        print('CANDIDATE_RESULT',winner,final,delta,summary['accepted'],flush=True)
        print('STUDY_COMPLETE',sha(path),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','split','dataset','out'):
        parser.add_argument(f'--{key}',type=Path,required=True)
    parser.add_argument('--worker',choices=('profile','fit'))
    parser.add_argument('--active',default=','.join(HEADS))
    parser.add_argument('--phase',choices=('pilot','refit'))
    parser.add_argument('--limit',type=json.loads)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--physical',type=int,choices=(1,2,4,8),default=2)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--warmup',type=int,default=0)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--receipt',type=Path)
    args = parser.parse_args()
    current = Study(args)
    active = tuple(args.active.split(','))
    if args.worker == 'fit':
        current.fit(active,{h:args.limit[h] for h in active},args.phase,args.physical,args.workers)
    elif args.worker == 'profile':
        meta = dict(active=list(active),physical=args.physical,workers=args.workers,device=args.device,warmup=args.warmup)
        try:
            model = current.model()
            opts = current.train.optimizers_for(model,active)
            stats = current.train.train_epoch(model,current.data('teacher_train'),opts,active,1,args.physical,args.workers,
                                              warmup=args.warmup,steps=args.steps)
            write(args.receipt,dict(**meta,**stats,status='ok',timed_images=stats['images']))
        except current.torch.cuda.OutOfMemoryError as error:
            write(args.receipt,dict(**meta,status='oom',error=str(error)))
            sys.exit(3)
    else:
        current.run()


if __name__ == '__main__':
    main()
