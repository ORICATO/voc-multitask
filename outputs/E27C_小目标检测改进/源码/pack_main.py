"""Create the self-contained inference checkpoint from unmodified E27 and the locked branch."""
import argparse
from pathlib import Path
from settings import WEIGHT
from detect import bundle,DEFAULT
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,default=WEIGHT)
    p.add_argument("--output",type=Path,default=DEFAULT)
    args=p.parse_args()
    if args.output.exists():p.error("Use an unused output path")
    bundle(args.checkpoint,args.output)
