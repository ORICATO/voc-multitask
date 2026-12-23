import csv
import json
import math
import runpy
import sys
from pathlib import Path


def main(dataset, output):
    with (output / "scores.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert [row["mode"] for row in rows] == ["native", "joint"]
    for row in rows:
        assert int(row["images"]) == 700
        scores = [float(row[key]) for key in ("macro_f1", "mAP50", "mIoU")]
        assert all(math.isfinite(score) and 0 <= score <= 1 for score in scores)
        assert math.isclose(sum(scores) / 3, float(row["mean"]), abs_tol=1e-10)
    evidence = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert evidence["epoch"] == 27 and evidence["test"]["images"] == 700
    assert evidence["validation"]["images"] == 315
    tests = {
        "classification": "check_predictions.py",
        "detection": "check_detection_predictions.py",
        "segmentation": "check_segmentation_predictions.py",
    }
    for mode in ("native", "joint"):
        for task, script in tests.items():
            path = output / mode / "predictions" / task
            print(f"\n{mode} / {task}", flush=True)
            checker = runpy.run_path(str(dataset / script))
            if task == "classification":
                check = checker["check"]
                check.__globals__.update(PRED_DIR=str(path), SPLIT_TEST=str(dataset / "split_test.txt"))
                assert check()
                assert len(list(path.iterdir())) == 20
            else:
                status = checker["main"](["--data-root", str(dataset), "--pred-dir", str(path)])
                assert status == 0
                assert len(list(path.iterdir())) == 700
    print("\nPassed all six course checks for both output modes.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
