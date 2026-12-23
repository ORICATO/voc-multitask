"""Reproduce the Penn-Fudan paired bootstrap after running evaluate_penn.py."""
import argparse
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bootstrap11 import bootstrap_penn


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE / "PennFudanPed")
    cli.add_argument("--out", type=Path, default=HERE / "output")
    cli.add_argument("--seed", type=int, default=20261205)
    cli.add_argument("--replicates", type=int, default=1000)
    args = cli.parse_args()
    bootstrap_penn(args.out, args.data, args.seed, args.replicates)
