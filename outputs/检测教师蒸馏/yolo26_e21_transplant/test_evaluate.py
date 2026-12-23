import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate import annotation_groups, instance_evidence, paired_report, recall_table, _save_ledger


def pred(boxes, labels, scores):
    return {"boxes":boxes,"labels":labels,"scores":scores}


class TransplantEvaluation(unittest.TestCase):
    def test_area_uses_half_open_intervals(self):
        self.assertIn("tiny",annotation_groups(.0099))
        self.assertEqual(annotation_groups(float(np.float32(.01))),("all","small_01_to_05","under5"))
        self.assertEqual(annotation_groups(float(np.float32(.05))),("all",))

    def test_one_to_one_duplicate_and_joint_confidence(self):
        # Candidate 1 also overlaps GT 1, but its best GT 0 was claimed first.
        gt={"boxes":[[0,0,10,10],[2,0,12,10]],"labels":[1,1]}
        boxes=[[0,0,10,10],[0,0,10,10],[2,0,12,10],[0,0,10,10]]
        raw=pred(boxes,[1,1,1,2],[.8,.8,.50,.9])
        joint=pred(boxes,[1,1,1,2],[.8,.8,.49,.49])
        events,fps=instance_evidence("test",[200,200],gt,dict(native=raw,joint=joint))
        self.assertEqual(fps,{"native":2,"joint":1})
        self.assertEqual([e["native"]["pred_index"] for e in events],[0,2])
        self.assertEqual([e["joint"]["hit"] for e in events],[True,False])
        self.assertEqual(recall_table(events,"joint")["tiny"],{"hits":1,"total":2,"recall_pct":50.})
        empty=pred([],[],[])
        events,fps=instance_evidence("empty",[20,20],{"boxes":[],"labels":[]},dict(native=empty,joint=empty))
        self.assertEqual((events,fps),([],{"native":0,"joint":0}))

    def test_paired_directions_and_winner_thresholds(self):
        vals="19954eacd9807295e46d80a4fb70857d20e3f57bc7d20e723e96e8fdd3fa4650"
        def fake(name,hits,score,ap):
            events=[]
            for j in range(53):
                matched={"hit":j<hits,"score":.9 if j<hits else None,"pred_index":0 if j<hits else None}
                events.append(dict(image_id=f"img{j}",gt_index=0,class_id=1,class_name="aeroplane",
                                   box=[0,0,1,1],area_fraction=.001,groups=["all","tiny","under5"],
                                   joint=matched,native=matched))
            m=dict(mean=np.float64(score),map50=ap,macro_f1=90,miou=np.float64(83),FP=120)
            return dict(name=name,split="val315",ids_sha256=vals,instances=events,native=m,joint=m,
                        native_class_probs_and_mask_sha256="same",
                        recall={k:recall_table(events,k) for k in ("native","joint")})
        scores={n:fake(n,h,s,ap) for n,h,s,ap in (
            ("base",12,85.,80.),("fcos3",10,84.,79.),("head",13,85.10,80.1),
            ("neck",14,85.3,80.4),("neck_kd",15,85.2,80.35))}
        result=paired_report(scores,"head")
        self.assertTrue(result["acceptance"]["passed"])
        self.assertFalse(result["tiny_goal"]["passed"])
        self.assertEqual(result["contrasts"]["head_vs_fcos3"]["joint"]["recall"]["tiny"]["gained_count"],3)
        self.assertEqual(result["contrasts"]["neck_kd_vs_neck"]["joint"]["recall"]["tiny"]["gained"][0]["image_id"],"img14")
        self.assertEqual(result["distillation"]["mean_direction"],"down")
        json.dumps(result,allow_nan=False)
        changed=copy.deepcopy(scores)
        changed["head"]["joint"]["map50"]=80.
        self.assertFalse(paired_report(changed,"head")["acceptance"]["passed"])
        changed["head"]["instances"][0]["class_id"]=2
        with self.assertRaisesRegex(ValueError,"identities"):
            paired_report(changed,"head")

    def test_ledger_hash_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"scores.jsonl.gz"
            rows=[dict(id="a",pred=pred([],[],[]))]
            h=_save_ledger(p,rows)
            self.assertEqual(_save_ledger(p,rows),h)
            with gzip.open(p,"rt",encoding="utf-8") as f:
                self.assertEqual(list(map(json.loads,f)),rows)


if __name__=="__main__":
    unittest.main()
