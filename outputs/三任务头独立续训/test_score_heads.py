import gzip
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import score_heads as scoring


class DualModes(unittest.TestCase):
    def setUp(self):
        labels=torch.tensor([16,1])
        box={"boxes":torch.tensor([[0.,0.,1.,1.],[1.,1.,3.,3.]]),"labels":labels,"scores":torch.tensor([.60,.55])}
        self.sample=dict(image_id="qa",original_size=(10,20),class_labels=torch.zeros(20,dtype=torch.int64),
                         original_labels=labels,original_boxes=box["boxes"],original_mask=torch.zeros(10,20,dtype=torch.uint8))
        self.sample["class_labels"][15]=1
        self.components=({0:torch.full((1,20),.2),1:torch.full((1,20),.6)},
                         {0:[box],1:[box]},
                         {j:(torch.zeros(1,21,5,5),[torch.zeros(10,20,dtype=torch.uint8)]) for j in (0,1)})
        self.geometry=SimpleNamespace(canvas_size=(10,20),original_size=(10,20),pad_xy=(0,0),resized_size=(10,20),flipped=False)

    def test_native_plant_does_not_inherit_joint_detection_vote(self):
        modes=("native","joint")
        record,_=scoring._image_record(self.sample,self.geometry,self.components,0,["none","all_heads"],modes,False)
        raw=scoring.unpack_row(record,"none","native")
        joint=scoring.unpack_row(record,"none","joint")
        self.assertFalse(raw["cls"][15])
        self.assertTrue(joint["cls"][15])
        self.assertGreater(raw["pred"]["scores"][0],.5)
        self.assertLess(joint["pred"]["scores"][0],.5)
        self.assertEqual(raw["tiny_detect"],[1,1])
        self.assertEqual(joint["tiny_detect"],[0,1])
        self.assertTrue(scoring.unpack_row(record,"all_heads","native")["cls"][15])

    def test_ledger_roundtrip_and_group_boundaries(self):
        record,_=scoring._image_record(self.sample,self.geometry,self.components,0,["none","cls"],
                                        ("native","joint"),False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"records.jsonl.gz"
            with gzip.open(path,"wt",encoding="utf-8") as f:f.write(json.dumps(record)+"\n")
            for mode in ("native","joint"):
                for combo in ("none","cls"):
                    restored,=scoring.iter_rows(path,combo,mode)
                    self.assertEqual(restored,scoring.unpack_row(record,combo,mode))
        groups=scoring._groups(np.asarray([[0,0,10,10],[0,0,20,25]],np.float32),(100,100))
        self.assertEqual(groups["tiny"].tolist(),[False,False])
        self.assertEqual(groups["small_01_to_05"].tolist(),[True,False])
        self.assertEqual(groups["under5"].tolist(),[True,False])

    def test_six_heads_share_backbone_and_independent_qa_covers_all_cells(self):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor=torch.nn.Parameter(torch.zeros(1))
                self.calls=0
            def forward(self,x):
                self.calls+=1
                return (x,)*4

        class Classify(torch.nn.Module):
            def __init__(self,delta):
                super().__init__()
                self.delta=delta
                self.calls=0
            def forward(self,x,g):
                self.calls+=1
                return torch.full((len(g),20),self.delta)
            def predict(self,x,threshold):
                p=x.sigmoid()
                return p,p>=threshold

        class Detect(torch.nn.Module):
            def __init__(self,delta):
                super().__init__()
                self.delta=delta
                self.calls=0
            def forward(self,x):
                self.calls+=1
                return x[0]
            def predict(self,x,g,**kwargs):
                return [dict(labels=torch.tensor([16]),boxes=torch.tensor([[0.,0.,1.,1.]]),
                             scores=torch.tensor([.6+.1*self.delta])) for _ in g]

        class Segment(torch.nn.Module):
            def __init__(self,delta):
                super().__init__()
                self.delta=delta
                self.calls=0
            def forward(self,x):
                self.calls+=1
                logits=torch.zeros(len(x[0]),21,4,4)
                logits[:,16]=self.delta
                return logits
            def predict(self,x,g):
                return [torch.full(o.original_size,16 if self.delta>0 else 0,dtype=torch.uint8) for o in g]

        class Heads(torch.nn.Module):
            def __init__(self,delta):
                super().__init__()
                self.classification=Classify(delta)
                self.detection=Detect(delta)
                self.segmentation=Segment(delta)
            def forward(self,x,g):
                return self.classification(x[-1],g),self.detection(x),self.segmentation(x)
            def predict(self,outputs,g,class_threshold,score_threshold,nms_iou):
                p,labels=self.classification.predict(outputs["c"],class_threshold)
                masks=self.segmentation.predict(outputs["segmentation"],g)
                boxes=self.detection.predict(outputs["d"],g,score_threshold=score_threshold,nms_iou=nms_iou)
                return [dict(**b,class_probabilities=v,class_present=cl,mask=m) for b,v,cl,m in zip(boxes,p,labels,masks)]

        class RefHeads(Heads):
            def forward(self,x,g):
                c,d,s=super().forward(x,g)
                return dict(c=c,d=d,segmentation=s)

        model=torch.nn.Module()
        model.backbone=Backbone()
        model.heads=RefHeads(-1.)
        edited=RefHeads(1.)
        n=7
        ids=[f"toy{i}" for i in range(n)]
        geo=SimpleNamespace(canvas_size=(32,32),original_size=(32,32),resized_size=(32,32),pad_xy=(0,0),flipped=False)
        mask=torch.zeros(32,32,dtype=torch.uint8)
        mask[0,1:21]=torch.arange(1,21,dtype=torch.uint8)
        samples=[dict(self.sample,image=torch.zeros(3,32,32),image_id=i,original_size=(32,32),geometry=geo,
                      original_mask=mask,class_labels=torch.ones(20,dtype=torch.long)) for i in ids]
        cfg=dict(class_threshold=.5,score_threshold=.05,nms_iou=.6)
        with patch.object(scoring,"_config",return_value=ids):
            matrix=scoring.score(model,edited,samples,cfg,qa=True)
            self.assertEqual(model.backbone.calls,2+8)
            self.assertEqual(len(matrix),8)
            for name in matrix:
                self.assertEqual(set(matrix[name]),{"native","joint"})
            old=matrix["none"]["native"]
            original_det_calls=model.heads.detection.calls
            original_seg_calls=model.heads.segmentation.calls
            only=scoring.native_head_metrics(model,samples,cfg,{"classification"})
            self.assertEqual(only,{"classification":old["macro_f1"]})
            self.assertEqual((model.heads.detection.calls,model.heads.segmentation.calls),
                             (original_det_calls,original_seg_calls))
            metrics=scoring.native_head_metrics(model,samples,cfg,scoring.HEADS)
            self.assertEqual(metrics,dict(classification=old["macro_f1"],detection=old["map50"],segmentation=old["miou"]))
            self.assertEqual(scoring.score(model,None,samples,cfg,combos={"none"},modes=("native",)),
                             {"none":{"native":old}})


if __name__=="__main__":
    unittest.main()
