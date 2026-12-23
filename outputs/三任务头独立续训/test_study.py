import unittest

from run_heads import CHOICES, HEADS, choose_epochs, lock_candidate, contrast_grid


class StudyChoices(unittest.TestCase):
    def test_head_rounds_are_native_and_do_not_pick_epoch_zero(self):
        value = {head: {0: 100., 1: 82., 2: 83., 3: 82., 4: 83., 5: 80., 6: 81.}
                 for head in HEADS}
        value['segmentation'][5] = 90.
        self.assertEqual(choose_epochs(value), dict(classification=2, detection=2, segmentation=5))

    def test_tied_candidate_uses_fewer_changed_heads_joint_then_fixed_order(self):
        grid = {c: {m: {'mean': 86.} for m in ('native','joint')} for c in CHOICES}
        grid['none']['joint']['mean'] = 99.
        self.assertEqual(lock_candidate(grid), dict(combo='cls', mode='joint'))
        grid['all_heads']['native']['mean'] = 90.
        self.assertEqual(lock_candidate(grid), dict(combo='all_heads', mode='native'))

    def test_fully_paired_contrasts(self):
        grid = {}
        for key,(c,d,s) in CHOICES.items():
            grid[key] = {}
            for mode in ('native','joint'):
                value = 80.+c+2*d+3*s+(4*c*d if mode=='joint' else 0.)
                grid[key][mode] = {m:value for m in ('macro_f1','map50','miou','mean')}
        result = contrast_grid(grid)
        self.assertEqual(result['interactions']['native']['cls_det']['mean'], 0.)
        self.assertEqual(result['interactions']['joint']['cls_det']['mean'], 4.)
        self.assertEqual(result['head_effects']['joint']['cls']['mean'], 3.)
        self.assertEqual(result['joint_minus_native']['cls_det']['mean'], 4.)


if __name__ == '__main__':
    unittest.main()
