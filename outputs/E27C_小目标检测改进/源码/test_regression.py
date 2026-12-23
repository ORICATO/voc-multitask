"""Regression checks. The final integration test needs the original model and the exported checkpoint."""
import unittest
import numpy as np
from settings import area512,ROOT,WEIGHT,ids,check_splits,image_path,read,WORK
from rank import merge,proposals_and_features,context_features
from measure import metrics

def example(boxes,classes,scores):
    return dict(boxes=np.array(boxes,dtype=np.float32).reshape(-1,4),labels=np.asarray(classes,dtype=int),scores=np.asarray(scores,dtype=float))
class Checks(unittest.TestCase):
    def test_scale_invariant_small(self):
        a=np.array([[0,0,31,32],[0,0,32,32],[0,0,64,16]],float)
        self.assertEqual((area512(a*2,(768,1024))<1024).tolist(),[True,False,False])
    def test_empty(self):
        d=example([],[],[])
        r=dict(**d,shape=(512,512),mask=np.zeros((512,512),np.uint8),confidence=np.zeros(20),p=np.zeros(20))
        x=proposals_and_features(r,d)
        self.assertEqual(x["X"].shape,(0,23))
        self.assertEqual(context_features(r,x,d).shape,(0,35))
        self.assertEqual(len(merge(r,x,np.array([]))["scores"]),0)
    def test_strong_same_class_not_duplicated(self):
        ref=dict(**example([[0,0,22,22]],[1],[.8]),shape=(512,512))
        d=example([[0,0,22,22],[0,0,22,22]],[1,2],[.4,.4])
        out=merge(ref,d,d["scores"])
        self.assertEqual(out['labels'].tolist(),[1,2])
    def test_maximum_count(self):
        ref=dict(**example([[0,0,16,16]]*100,[1]*100,[.01]*100),shape=(512,512))
        d=example([[i*16,30,i*16+15,45] for i in range(10)],[3]*10,[.2]*10)
        out=merge(ref,d,d["scores"],budget=6)
        self.assertEqual(len(out["scores"]),100)
        self.assertEqual((out["labels"]==3).sum(),6)
    def test_duplicate_not_double_counted(self):
        d=example([[0,0,10,10],[0,0,10,10]],[2,2],[.9,.8])
        g=dict(**example([[0,0,10,10]],[2],[1]),shape=(512,512))
        a=metrics([d],[g],verify=True)
        self.assertEqual((a["sHit50"],a["small_tp50"],a["small_fp50"]),(1,1,1))
    def test_data_split(self):check_splits()
    def test_checkpoint_roundtrip(self):
        from detect import load_detector,from_original,DEFAULT
        import torch
        if not (DEFAULT.is_file() and WEIGHT.is_file()):
            self.skipTest("Full and original checkpoints required")
        device="cuda" if torch.cuda.is_available() else "cpu"
        a=load_detector(DEFAULT,device)
        b=from_original(WEIGHT,"S",device)
        self.assertEqual(a.config,b.config)
        self.assertEqual(a.base,b.base)
        bstate=b.state_dict()
        self.assertEqual(a.state_dict().keys(),bstate.keys())
        for k,r in a.state_dict().items():torch.testing.assert_close(r,bstate[k],atol=0.,rtol=0.)
        image=image_path(ids("validation")[0])
        x=a.predict(image);y=b.predict(image)
        for k in x:np.testing.assert_array_equal(x[k],y[k])
if __name__=="__main__":unittest.main()
