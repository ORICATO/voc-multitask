"""Verify a saved deployment against the formal per-image evaluation ledger."""

import argparse
import gzip
import json
import os
from pathlib import Path
import site

from run import digest_ids, load_deployment, read, sha, write_json


def main(folder, dataset, split):
    if os.environ.get('VOC_YOLO_SITE'):
        site.addsitedir(os.environ['VOC_YOLO_SITE'])
    import numpy as np
    import torch
    import run_wsp as course

    summary = read(folder / 'transplant_summary.json')
    winner = summary['selection']['winner']
    weights = folder / 'checkpoints' / f'{winner}.pth'
    if sha(weights) != summary['weights'][winner]:
        raise ValueError('The deployment checkpoint does not match the formal run')
    ledger = folder / 'scores' / f'{winner}.jsonl.gz'
    with gzip.open(ledger, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    ids = read(split)['validation']
    if [row['id'] for row in rows] != ids or len(ids) != 315:
        raise ValueError('The original validation ledger is incomplete')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_deployment(weights)
    ds = course.VOCMultiTask(dataset, ids, False, canvas=512, with_original=True)
    candidates = 0
    with torch.inference_mode():
        for start in range(0, len(ds), 6):
            samples = [ds[i] for i in range(start, min(start + 6, len(ds)))]
            geometry = [s['geometry'] for s in samples]
            inputs = torch.stack([s['image'] for s in samples]).cuda()
            outputs = model(inputs, geometry)
            raw = model.predict(outputs, geometry)
            for idx, (sample, geo, pred) in enumerate(zip(samples, geometry, raw, strict=True)):
                original = rows[start + idx]
                expected = original['pred']
                q = course.apply_selected(pred, outputs['segmentation'][idx], geo, course.RULE)
                joint = course.row_record(sample, q)
                np.testing.assert_array_equal(joint['pred']['labels'], expected['labels'])
                np.testing.assert_allclose(joint['pred']['boxes'], expected['boxes'], atol=.001, rtol=0)
                np.testing.assert_allclose(joint['pred']['scores'], expected['scores'], atol=1e-6, rtol=0)
                np.testing.assert_allclose(pred['scores'].cpu().numpy(), original['native_scores'], atol=1e-6, rtol=0)
                if joint['cls'] != original['cls'] or joint['cm'] != original['cm']:
                    raise ValueError(f"Joint class or mask metrics differ for {original['id']}")
                candidates += len(expected['labels'])
    if candidates == 0:
        raise ValueError('The deployment verifier did not see any boxes')
    receipt = dict(winner=winner, images=len(ids), independent_detector_replay=True, candidates=candidates,
                   checkpoint_sha256=sha(weights), ledger_sha256=sha(ledger), ids_sha256=digest_ids(ids))
    write_json(folder / 'deployment_replay.json', receipt)
    print('DEPLOYMENT_REPLAY', receipt, flush=True)
    keys = ('macro_f1', 'map50', 'miou', 'mean')
    print('LOCKED', summary['selection'], flush=True)
    for arm, metrics in summary['scores'].items():
        small = metrics['recall']['joint']
        print('RESULT', arm, 'native', [round(metrics['native'][key], 6) for key in keys],
              'joint', [round(metrics['joint'][key], 6) for key in keys],
              'tiny', small['tiny']['hits'], 'small', small['small_01_to_05']['hits'],
              'FP', metrics['joint']['FP'], 'params', metrics['parameters'],
              'latency_ms', metrics['latency']['median_ms'], flush=True)
    print('ACCEPTANCE', summary['comparison']['acceptance'], summary['comparison']['tiny_goal'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    args = parser.parse_args()
    main(args.run, args.dataset, args.split)
