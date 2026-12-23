import unittest

import torch

from optimization import (
    BIAS_KEY,
    EDITS,
    JOINTS,
    SCALE_DELTA,
    SCALE_KEY,
    STRIDES,
    choose_on_development,
    effective_joint_digest,
    edited_state,
    meets_release_gate,
    replay_distances,
    score_joint,
)


class FixtureContext:
    def __init__(self):
        self.p = torch.zeros(20)
        self.labels = torch.tensor([1, 2, 16])
        self.scores = torch.tensor([0.72, 0.41, 0.56])
        self.support = torch.tensor([0.0, 0.15, 0.0])
        self.det_max = self.per_class_max(self.scores)

    def per_class_max(self, scores):
        return torch.zeros_like(self.p).scatter_reduce_(
            0, self.labels - 1, scores, reduce="amax", include_self=True
        )


class OptimizationTest(unittest.TestCase):
    def test_exactly_one_rule_parameter_varies_and_plant_keeps_its_exception(self):
        self.assertEqual(len(JOINTS), 9)
        self.assertEqual(len({entry.name for entry in JOINTS}), 9)
        base = JOINTS[0]
        for variant in JOINTS[1:]:
            self.assertEqual(sum(a != b for a, b in zip(base.values, variant.values)), 1)
        ctx = FixtureContext()
        present, scores = score_joint(ctx, base, plant_index=15)
        self.assertEqual(torch.where(present)[0].tolist(), [1, 15])
        self.assertTrue(torch.allclose(scores, ctx.scores * (0.65 + 0.35 * (4 * ctx.support).clamp(max=1).sqrt())))
        low_direct = next(v for v in JOINTS if v.direct == 0.70)
        self.assertEqual(torch.where(score_joint(ctx, low_direct, 15)[0])[0].tolist(), [0, 1, 15])

    def test_replay_applies_scale_before_softplus_and_does_not_replace_state(self):
        scales = torch.tensor([1.01, 1.02, 0.99, 0.97, 1.04])
        bias = torch.arange(21, dtype=torch.float32)
        state = {SCALE_KEY: scales, BIAS_KEY: bias, "other": torch.ones(3)}
        edited = edited_state(state, EDITS[-1])
        torch.testing.assert_close(edited[SCALE_KEY], scales + torch.tensor(SCALE_DELTA))
        torch.testing.assert_close(edited[BIAS_KEY][1:], bias[1:])
        self.assertEqual(float(edited[BIAS_KEY][0]), -1.0)
        self.assertEqual(float(state[BIAS_KEY][0]), 0.0)
        self.assertIs(edited["other"], state["other"])
        raws = [torch.tensor([-2.0, 0.0, 3.0]) for _ in STRIDES]
        distances = replay_distances(raws, edited[SCALE_KEY])
        for raw, scale, stride, result in zip(raws, edited[SCALE_KEY], STRIDES, distances):
            torch.testing.assert_close(result, torch.nn.functional.softplus(raw * scale) * stride)

    def test_only_development_scores_select_candidate_and_ties_prefer_baseline(self):
        base = (EDITS[0], JOINTS[0])
        adjusted = (EDITS[1], JOINTS[1])
        self.assertEqual(choose_on_development({adjusted: 0.86, base: 0.86}), base)
        self.assertEqual(choose_on_development({base: 0.86, adjusted: 0.861}), adjusted)
        self.assertFalse(meets_release_gate(0.861, 0.862, 0.862, 0.861, 0.8604))
        self.assertFalse(meets_release_gate(0.862, 0.861, 0.8603, 0.859, 0.8604))
        self.assertTrue(meets_release_gate(0.862, 0.861, 0.862, 0.860, 0.8604))

    def test_rule_digest_covers_thresholds_and_implementation(self):
        baseline = effective_joint_digest(JOINTS[0], "1" * 64, "2" * 64)
        self.assertEqual(len(baseline), 64)
        self.assertEqual(baseline, effective_joint_digest(JOINTS[0], "1" * 64, "2" * 64))
        self.assertNotEqual(baseline, effective_joint_digest(JOINTS[1], "1" * 64, "2" * 64))
        self.assertNotEqual(baseline, effective_joint_digest(JOINTS[0], "1" * 64, "3" * 64))


if __name__ == "__main__":
    unittest.main()
