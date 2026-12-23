"""Regression checks for the fixed S+ package and region protection."""
from pathlib import Path
import numpy as np
import torch,unittest
from settings import ROOT,WORK,ids,image_path,read,check_splits,digest
from plus import DEFAULT,load_plus,lock,from_delta,CHECKPOINT
from inference import preprocess
from edge_input import selected
from roi import coords
from consensus import apply_field
from validate_plus import protect
from voc_kd_inputs.voc_heads import ImageGeometry
from dual import dual

class Tests(unittest.TestCase):
    def test_selection_integrity(self):
        manifest=lock()
        self.assertEqual(manifest["primary"],"S+")
        for group in ("development","review"):
            self.assertEqual(digest(ROOT/(group+"_ids.txt")),manifest[("dev" if group=="development" else group)+"_ids_sha256"])
        self.assertFalse(set(ids("development"))&set(ids("review")))
        for meta in manifest["weights"].values():
            self.assertEqual(digest(ROOT/"增量参数"/meta["path"]),meta["sha256"])

    def test_area_gate(self):
        d=dict(boxes=np.array([[0,0,63,64],[0,0,64,64],[0,0,180,120],[0,0,300,300]],np.float32),
               scores=np.array([.5,.4,.01,.001]),shape=(384,512))
        self.assertEqual(selected(d).tolist(),[1,2])
        d.update(boxes=d["boxes"]*2,shape=(768,1024))
        self.assertEqual(selected(d).tolist(),[1,2])

    def test_coordinates(self):
        g=ImageGeometry.letterbox((200,400))
        b=np.array([[0,0,400,200],[100,50,300,150]],np.float32)
        np.testing.assert_allclose(coords(b,g),[[0,.25,1,.75],[.25,.375,.75,.625]],atol=1.e-6,rtol=0.)

    def test_protection(self):
        d=dict(boxes=np.array([[0,0,24,24],[0,0,120,120]],np.float32),scores=np.array([.45,.38]),labels=np.array([1,4]),shape=(384,512))
        extra=dict(index=selected(d),corrected=np.array([[1.,3.,130.,130.]]),voted=d['boxes'][1:],
                   signals={"semantic":np.array([.90])},high=np.array([.4]),quality=np.array([.7]),competition=np.zeros(1))
        new=apply_field(d,extra,**lock()["plans"]["S+"]["det"]["update"])
        self.assertEqual(protect(d,new,d["shape"]),1)
        self.assertEqual(list(new["labels"]),[4,1])

    def test_empty(self):
        d=dict(boxes=np.empty((0,4)),labels=np.empty((0,),int),scores=np.empty((0,)),shape=(300,400))
        result=apply_field(d,dict(index=selected(d)))
        self.assertEqual(result["boxes"].shape,(0,4))
        self.assertEqual(protect(d,result,d["shape"]),0)

    def test_roundtrip(self):
        if not (DEFAULT.is_file() and CHECKPOINT.is_file() and image_path(ids("validation")[0]).exists()):
            self.skipTest("Provide exported and original weights and validation images")
        check_splits()
        device="cuda" if torch.cuda.is_available() else "cpu"
        a=load_plus(DEFAULT,device)
        b=from_delta(device)
        self.assertEqual(a.selection,b.selection)
        bs=b.state_dict()
        self.assertEqual(a.state_dict().keys(),bs.keys())
        for k,r in a.state_dict().items():torch.testing.assert_close(r,bs[k],atol=0,rtol=0)
        batch=[preprocess(image_path(n),512) for n in ids('validation')[:4]]
        variants=['S','S+','Loc','Lite','Balance','MaskOnly','BoxOnly']
        calls=[]
        hook=a.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
        full=a.compare(batch,variants)
        hook.remove()
        self.assertEqual(calls,[4])
        orig=b.compare(batch,variants)
        for k in variants:
            for x,y,z in zip(full[k],orig[k],full["S"]):
                for f in x:np.testing.assert_array_equal(x[f],y[f])
                for f in ("class_present","class_probabilities"):np.testing.assert_array_equal(x[f],z[f])
                protect(z,x,z["mask"].shape)
        solo=a(batch)
        for j,r in enumerate(solo):
            for f in r:np.testing.assert_array_equal(r[f],full["S+"][j][f])
            for f in ("boxes","labels","scores"):np.testing.assert_array_equal(r[f],full["BoxOnly"][j][f])
            np.testing.assert_array_equal(r["mask"],full["MaskOnly"][j]["mask"])
        self.assertFalse(a.training)
        self.assertFalse(any(p.requires_grad for p in a.parameters()))
if __name__=="__main__":unittest.main()
