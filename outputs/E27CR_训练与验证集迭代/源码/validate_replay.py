"""Verify independent batch-4 runs against the original frozen batch-4 outputs."""
import argparse,csv
from pathlib import Path
import numpy as np
from settings import ROOT,ids,digest,read,write

def check(reference,output):
    if reference.resolve()==output.resolve():raise ValueError("Choose independent folders")
    ref=read(reference/"final.json")
    new=read(output/"final.json")
    for k in ("checkpoint","selection","n_images","batch_size","batches","backbone_images","classification_same","protected"):
        if new[k]!=ref[k]:raise AssertionError(k)
    assert new["n_images"]==new["backbone_images"]==new["classification_same"]==315
    assert new["batch_size"]==4 and "R" in new["scores"] and "S+" in new["scores"]
    for k,group in new["scores"].items():
        assert group==ref["scores"][k],k
    def audit(p):
        with (p/"image_checks.csv").open(encoding="utf-8-sig") as file:return list(csv.DictReader(file))
    old=audit(reference);now=audit(output)
    assert [r["image_id"] for r in now]==ids("validation")
    for a,b in zip(old,now,strict=True):
        assert a==b,(a["image_id"],[k for k in a if a[k]!=b[k]])
    for p in list(output.glob("*.npz")):
        prior=reference/p.name
        if prior.exists():
            with np.load(prior,allow_pickle=False) as one,np.load(p,allow_pickle=False) as two:
                for k in two.files:np.testing.assert_array_equal(one[k],two[k])
    summary=dict(checkpoint=new["checkpoint"],selection=new["selection"],n_images=len(old),batch=new["batch_size"],
      scores_equal=list(new["scores"]),detection_and_mask_hashes_equal=len(old),
      image_checks=digest(output/"image_checks.csv"),classification_unchanged_vs_baseline=len(now),backbone_images=new["backbone_images"])
    print(summary)
    return summary
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,default=ROOT/"评估")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--record",type=Path)
    a=p.parse_args()
    evidence=check(a.reference,a.output)
    if a.record:write(a.record,evidence)

