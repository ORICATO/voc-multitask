import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate_feature import acceptance, paired_bootstrap, RankedEvaluation, write_report


ROOT = Path(__file__).resolve().parents[3]
METRIC_CANDIDATES = (
    ROOT / "tmp/external11/cloudpack/check_unpack/course/metrics.py",
    Path(os.environ.get("VOC_PROJECT", ROOT)) / "基线（不包括权重）/_train/metrics.py",
    Path(os.environ.get("VOC_CLOUD_ROOT", ROOT)) / "_train/metrics.py",
)
COURSE_METRICS = next((path for path in METRIC_CANDIDATES if path.is_file()), None)


def load_course_metrics():
    spec = importlib.util.spec_from_file_location("course_metrics", COURSE_METRICS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(i, labels, pred, gt, counts):
    indices = [index for index, value in counts.items() if value]
    return {
        "id": str(i),
        "y": labels,
        "cls": [True] * 20,
        "gt": {"boxes": [box for box, _ in gt], "labels": [label for _, label in gt]},
        "pred": {
            "boxes": [box for box, _, _ in pred],
            "labels": [label for _, label, _ in pred],
            "scores": [score for _, _, score in pred],
        },
        "cm": [indices, [counts[index] for index in indices]],
    }


def metrics(mean=85.0, ap=80.0, cls=92.5, seg=82.5, tiny=12, fp=90):
    return {
        "joint": {"mean": mean, "map50": ap, "macro_f1": cls, "miou": seg},
        "detection": {"joint": {"tiny_hits": tiny, "FP": fp}},
    }


class AcceptanceTests(unittest.TestCase):
    def test_inclusive_thresholds_and_net_fp(self):
        baseline = metrics(mean=85.01)
        gt = metrics()
        fkd = metrics(mean=85.10, ap=80.7, cls=92.3, seg=82.3, tiny=11, fp=93)
        result = acceptance(fkd, gt, baseline)
        self.assertTrue(result["passes"])
        self.assertTrue(result["candidate"])
        self.assertEqual(result["observed"]["net_fp"], 3)

    def test_deterioration_and_frozen_start_checked_independently(self):
        bad = acceptance(metrics(mean=85.2, ap=80.0, tiny=10, fp=94), metrics(), metrics())
        self.assertFalse(bad["passes"])
        self.assertFalse(bad["checks"]["map50"])
        self.assertFalse(bad["checks"]["tiny_hits"])
        self.assertFalse(bad["checks"]["net_fp"])
        above_gt = acceptance(metrics(mean=85.2, ap=80.4), metrics(), metrics(mean=85.2))
        self.assertTrue(above_gt["passes"])
        self.assertFalse(above_gt["candidate"])


class ReportTests(unittest.TestCase):
    def test_stability_uses_paired_seed_42_interval_and_matching_rounds(self):
        fixed = metrics()
        fixed["native"] = dict(fixed["joint"])
        fixed["detection"]["native"] = dict(fixed["detection"]["joint"])
        for mode in ("native", "joint"):
            fixed["detection"][mode]["crowded_hits"] = 0

        def comparison(seed, epochs, low):
            fkd = f"A0_FKD_s{seed}"
            gt = f"A0_GT_s{seed}"
            return {
                "base": "A0_base", "fkd": fkd, "gt": gt, "epochs": epochs, "planned_epochs": 6,
                "passes": True, "candidate": True, "bootstrap": {"joint": {"mean": {"low": low, "high": .50}}},
                "observed": {"joint_delta_pp": {"mean": .2, "map50": .5}, "tiny_hits_delta": 0, "net_fp": 0},
                "checks": {}, "arms": {"A0_base": fixed, fkd: fixed, gt: fixed},
                "paired": {f"{fkd}_vs_{gt}": {"joint": {"FP": {"added": 1, "removed": 1}}}},
                "fkd_minus_historical_pp": {"output_kd": .01},
            }

        with tempfile.TemporaryDirectory() as path:
            stable = write_report(path, [comparison(42, 6, .01), comparison(43, 6, -.02)], {}).read_text(encoding="utf-8")
            partial = write_report(path, [comparison(42, 6, .01), comparison(43, 4, .01)], {}).read_text(encoding="utf-8")
            self.assertIn("稳定提升", stable)
            self.assertNotIn("稳定提升", partial)
            self.assertIn("阶段性结果", partial)


@unittest.skipUnless(COURSE_METRICS is not None, "Authenticated course metric implementation unavailable")
class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.course = load_course_metrics()
        self.a = [0, 0, 10, 10]
        self.b = [30, 30, 40, 40]

    def test_exact_voc_ap_with_tied_hits_duplicate_draws_and_missing_classes(self):
        rows = [
            row(0, [1] * 20, [(self.a, 1, .9), (self.a, 1, .9), (self.b, 1, .9)], [(self.a, 1), (self.b, 1)], {0: 100, 22: 50}),
            row(1, [0] * 20, [(self.a, 1, .9), (self.b, 1, .89)], [(self.b, 1)], {0: 20, 1: 2}),
            row(2, [-1] * 20, [], [(self.a, 2)], {0: 9, 22: 14}),
        ]
        ranked = RankedEvaluation(rows, "joint", self.course.box_iou)
        counts = np.asarray([[1, 1, 1], [4, 1, 0], [1, 3, 0], [0, 0, 3]])
        result = ranked.score(counts)
        for r, weights in enumerate(counts):
            repeated = [item for item, multiplicity in zip(rows, weights, strict=True) for _ in range(multiplicity)]
            prediction = [{k: np.asarray(v) for k, v in item["pred"].items()} for item in repeated]
            truth = [{k: np.asarray(v) for k, v in item["gt"].items()} for item in repeated]
            ap = 100 * self.course.detection_map(prediction, truth)[0]
            f1 = 100 * self.course.macro_f1([item["cls"] for item in repeated], [item["y"] for item in repeated])
            self.assertAlmostEqual(result[r, 0], f1)
            self.assertAlmostEqual(result[r, 1], ap)

    def test_zero_effect_has_zero_interval_and_nonzero_seed_is_deterministic(self):
        rows = [
            row(0, [1] * 20, [(self.a, 1, .9)], [(self.a, 1)], {0: 15, 22: 90}),
            row(1, [-1] * 20, [(self.a, 1, .9)], [(self.b, 1)], {0: 39, 22: 4}),
        ]
        for item in rows:
            item["native_tasks"] = {"cls": item["cls"], "cm": item["cm"]}
            item["native_scores"] = item["pred"]["scores"]
        stats = {"GT": {}, "FKD": {}}
        for mode in ("native", "joint"):
            result = RankedEvaluation(rows, mode, self.course.box_iou).score(np.ones((1, 2), dtype=int))[0]
            for name in stats:
                stats[name][mode] = dict(zip(("macro_f1", "map50", "miou", "mean"), result, strict=True))
        intervals = paired_bootstrap(rows, rows, stats["GT"], stats["FKD"], self.course.box_iou, repeats=13)
        self.assertEqual(intervals["joint"]["mean"], {"low": 0.0, "high": 0.0})
        self.assertEqual(intervals["native"]["map50"], {"low": 0.0, "high": 0.0})


if __name__ == "__main__":
    unittest.main()
