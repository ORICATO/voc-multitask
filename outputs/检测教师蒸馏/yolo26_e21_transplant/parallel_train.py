"""Measure and, if faster, run independent E21 arms concurrently on the same T4."""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

import run


ROOT = Path('/workspace/voc_epoch21_verify_20261204')
WORK = Path(__file__).resolve().parent
RESULT = WORK / 'run'


class CompatibleStudy(run.Study):
    def compact(self, metrics):
        return json.loads(json.dumps(super().compact(metrics), allow_nan=False))


def study():
    return CompatibleStudy(argparse.Namespace(
        base=ROOT / 'best_epoch21_model.pth', teacher=Path('/workspace/voc_lab4/yolo26l.pt'),
        split=ROOT / 'det_teacher_pilot_v1/run/split.json', dataset=Path('/workspace/test_3/VOCdataset'),
        out=RESULT, profile_only=False, physical_batch=2,
    ))


def worker(args):
    current = study()
    current.torch.set_num_threads(2)
    physical = run.read(RESULT / 'profile.json')['physical']
    if args.phase == 'benchmark':
        model = current.model(args.arm)
        epoch = 1 if args.arm == 'neck_kd' else 2
        stats = current.train_epoch(model, current.optimizer(model), current.dataset('teacher_train'),
                                    args.arm, epoch, physical, profile=True)
        print('PARALLEL_WORKER_BENCHMARK', args.arm, stats, flush=True)
    else:
        path = RESULT / args.phase / args.arm / 'resume.pth'
        if path.is_file():
            try:
                current.torch.load(path, map_location='cpu', weights_only=True)
            except Exception as error:
                import pickle
                if not isinstance(error, pickle.UnpicklingError) or 'numpy' not in str(error):
                    raise
                backup = path.with_suffix('.before_json.pth')
                if not backup.is_file():
                    os.link(path, backup)
                # This is our own checkpoint, produced by the versioned E21 study in this directory.
                obj = current.torch.load(path, map_location='cpu', weights_only=False)
                assert obj['protocol']['provenance'] == current.provenance
                obj['history'] = json.loads(json.dumps(obj['history'], allow_nan=False))
                run.save_torch(current.torch, path, obj)
                current.torch.load(path, map_location='cpu', weights_only=True)
                print('REPAIRED_RESUME_SCALARS', args.arm, args.phase, flush=True)
        current.fit(args.arm, args.phase, args.epochs, physical)


def worker_set(arms, phase, limit, concurrent):
    work = iter(arms)
    active = []
    try:
        while True:
            while len(active) < concurrent:
                arm = next(work, None)
                if arm is None:
                    break
                proc = subprocess.Popen([sys.executable, '-u', __file__, '--arm', arm, '--phase', phase, '--epochs', str(limit)])
                active.append((arm, proc))
            if not active:
                return
            while not any(proc.poll() is not None for _, proc in active):
                time.sleep(.2)
            for arm, proc in list(active):
                if proc.poll() is not None:
                    active.remove((arm, proc))
                    if proc.returncode != 0:
                        raise RuntimeError(f'{phase} {arm} worker exit {proc.returncode}')
    finally:
        for _, proc in active:
            proc.terminate()
        for _, proc in active:
            proc.wait()


def monitor(arm_set, width):
    out = RESULT / f'gpu_samples_{width}.log'
    cmd = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits', '--loop-ms=250']
    with out.open('w') as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.DEVNULL)
        start = time.monotonic()
        try:
            worker_set(arm_set, 'benchmark', 1, width)
        finally:
            process.terminate()
            process.wait()
        elapsed = time.monotonic() - start
    reads = [tuple(map(int, row.split(','))) for row in out.read_text().splitlines() if ',' in row]
    return dict(seconds=elapsed, images=128, images_per_second=128 / elapsed, samples=len(reads),
                mean_gpu_percent=statistics.mean(r[0] for r in reads), max_memory_mib=max(r[1] for r in reads))


def earlier_process():
    found = []
    for candidate in Path('/proc').glob('[0-9]*'):
        try:
            cmd = (candidate / 'cmdline').read_bytes().split(b'\0')
            if b'run.py' in cmd and (candidate / 'cwd').readlink() == WORK:
                found.append(int(candidate.name))
        except OSError:
            continue
    if len(found) > 1:
        raise RuntimeError('Multiple original training processes')
    return found[0] if found else None


def main(args):
    if args.arm:
        worker(args)
        return
    pid = earlier_process()
    if pid and (RESULT / 'parallel_benchmark.json').is_file():
        return
    if pid:
        os.kill(pid, signal.SIGSTOP)
    try:
        receipt = RESULT / 'parallel_benchmark.json'
        if receipt.is_file():
            width = run.read(receipt)['chosen']
        else:
            arms = ('neck', 'neck_kd')
            serial = monitor(arms, 1)
            parallel = monitor(arms, 2)
            width = 2 if parallel['images_per_second'] >= 1.08 * serial['images_per_second'] else 1
            run.write_json(receipt, dict(serial=serial, parallel=parallel, chosen=width))
            print('PARALLEL_BENCHMARK', dict(serial=serial, parallel=parallel, chosen=width), flush=True)
        if pid and width == 1:
            return
        if pid:
            os.kill(pid, signal.SIGTERM)
            os.kill(pid, signal.SIGCONT)
            for _ in range(40):
                if not Path(f'/proc/{pid}').exists():
                    break
                time.sleep(.25)
            else:
                raise RuntimeError('Original process did not exit after saving prior complete epochs')
            pid = None
        worker_set(run.DEV_ARMS, 'pilot', 6, width)
        dev = {arm: {row['epoch']: row['dev'] for row in run.read(RESULT / 'pilot' / arm / 'history.json')}
               for arm in run.DEV_ARMS}
        selected = run.lock_selection(dev)
        print('PARALLEL_SELECTION', selected, flush=True)
        worker_set(run.DEV_ARMS, 'refit', selected['epoch'], width)
        study().run()
    finally:
        if pid and Path(f'/proc/{pid}').exists():
            os.kill(pid, signal.SIGCONT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=run.DEV_ARMS)
    parser.add_argument('--phase', choices=('benchmark', 'pilot', 'refit'))
    parser.add_argument('--epochs', type=int, default=6)
    main(parser.parse_args())
