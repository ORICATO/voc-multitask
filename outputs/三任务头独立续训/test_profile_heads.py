import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from profile_heads import TASKS, _combine, _measure, choose, profile


RES = {"loader_workers": [0], "devices": [0], "gpus": [{"device": 0, "smi_index": 0, "memory_used_mib": 0}]}


def sample(speed, peak, mode="shared", status="ok"):
    return {"status": status, "complete_images_per_second": speed, "peak_memory_mib": peak,
            "mode": mode, "physical": 4, "workers": 0, "parallel": 1, "devices": [0]}


def receipt(active, start, end):
    return {"active": active, "timed_images": 64, "timed_start_unix": start, "timed_end_unix": end,
            "seconds": end-start, "data_wait_seconds": .2, "peak_allocated_bytes": 2048}


class ProfileTests(unittest.TestCase):
    def test_lower_memory_wins_only_inside_three_percent(self):
        slow, close, fastest = sample(96.9, 900), sample(97, 1050), sample(100, 2000, "independent")
        self.assertEqual(choose(RES, [slow, close, fastest]), close)
        self.assertEqual(choose(RES, [slow, fastest, sample(1000, 0, status="oom")]), fastest)

    def test_three_completed_heads_are_64_images_with_overlap_and_idle_gaps(self):
        runs = [receipt([TASKS[0]], 10, 15), receipt([TASKS[1]], 12, 16), receipt([TASKS[2]], 18, 19)]
        stats = _combine(runs)
        self.assertEqual(stats["timed_images"], 64)
        self.assertEqual(stats["seconds"], 9)
        self.assertEqual(stats["timed_union_seconds"], 7)
        self.assertEqual(stats["timed_envelope_seconds"], 9)
        self.assertAlmostEqual(stats["complete_images_per_second"], 64/9)
        with self.assertRaises(ValueError):
            _combine(runs[:2])

    def test_fallback_only_after_shared_grid_exhausted(self):
        def fake_measure(cmd, output, resources, spec):
            ok = spec["physical"] == 1
            return {**sample(64, 120), **spec, "status": "ok" if ok else "oom"}
        with tempfile.TemporaryDirectory() as tmp, patch("profile_heads.hardware", return_value=RES), \
                patch("profile_heads._measure", side_effect=fake_measure):
            data = profile(["python", "runner.py"], Path(tmp))
            self.assertEqual(data["chosen"]["physical"], 1)
            self.assertEqual([x["physical"] for x in data["samples"] if x["mode"]=="shared"], [2,4,8,1])
            self.assertEqual(json.loads((Path(tmp)/"profile.json").read_text())["chosen"], data["chosen"])

    def test_real_child_receipts_account_for_three_heads_and_two_device_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root/"worker.py"
            script.write_text(
                "import json,sys,time,pathlib,os\n"
                "args=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
                "pathlib.Path(os.environ['HEAD_PROFILE_READY']).touch()\n"
                "while not pathlib.Path(os.environ['HEAD_PROFILE_GO']).exists(): time.sleep(.005)\n"
                "start=time.time();time.sleep(.16)\n"
                "end=time.time();values=dict(status='ok',active=args['--active'].split(','),"
                "physical=int(args['--physical']),workers=int(args['--workers']),device=int(args['--device']),"
                "warmup=2,steps=8,timed_images=64,timed_start_unix=start,timed_end_unix=end,"
                "data_wait_seconds=.01,seconds=end-start,peak_allocated_bytes=1000000)\n"
                "pathlib.Path(args['--receipt']).write_text(json.dumps(values))\n", encoding="utf-8")
            spec = dict(mode="independent", physical=2, workers=0, parallel=2, devices=[0,0], order=list(TASKS))
            with patch("profile_heads._gpu_rows", return_value=[]):
                result = _measure([sys.executable,str(script)], root, RES, spec)
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["timed_images"], 64)
            self.assertEqual(len(result["processes"]), 3)
            self.assertGreaterEqual(result["cold_wall_seconds"], result["seconds"])
            self.assertTrue(all(x["returncode"] == 0 for x in result["processes"]))
            self.assertTrue(result["initial_barrier"])
            first, second = [x["timing"] for x in result["processes"][:2]]
            self.assertLess(second["timed_start_unix"], first["timed_end_unix"])


if __name__ == "__main__":
    unittest.main()
