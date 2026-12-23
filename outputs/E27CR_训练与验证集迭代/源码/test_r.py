"""Regression checks for the released E27C-R model and the validation protocol."""
import csv,unittest,os
import numpy as np
import torch
from rstudy import ROOT,WEIGHT,LISTS,SHA,ids,image_path,digest,read,protocol
from rmodel import lock,DEFAULT,load_r,from_delta
from verify_r import protect
from transfer import context,merge
from inference import preprocess
from val_metrics import match_one_image,mask_scores,confusion
from stability import det_config
from settings import DATA

def base(bxs,scores):
    shape=(512,512)
    return dict(shape=shape,boxes=np.array(bxs,dtype=np.float32).reshape(-1,4),labels=np.ones(len(bxs),dtype=np.int64),
        scores=np.array(scores,dtype=np.float64),mask=np.ones(shape,dtype=np.uint8),
        class_probabilities=np.ones(20),quality=np.ones(len(bxs)))

class Checks(unittest.TestCase):
    def test_splits(self):
        for k,h in LISTS.items():
            self.assertEqual(digest(ROOT/(k+"_ids.txt")),h)
        self.assertFalse(set(ids("train"))&set(ids("validation")))
        self.assertEqual(set(ids("validation")),set(ids("development"))|set(ids("review")))
        self.assertFalse(set(ids("development"))&set(ids("review")))
        if (DATA/"split_trainval.txt").exists():protocol()

    def test_lock(self):
        s=lock()
        self.assertEqual(s["splits"],LISTS)
        self.assertEqual(s["baseline"],SHA)
        for k,rec in s["weights"].items():
            self.assertEqual(digest(ROOT/"增量"/rec["path"]),rec["sha256"])
            meta=read(ROOT/"训练记录"/k/"train.json")
            self.assertEqual(meta["train_ids_hash"],LISTS["train"])
            self.assertEqual(meta["base"],SHA)
        for k,v in s["dev_tables"].items():
            self.assertEqual(digest(ROOT/k),v["sha256"])
            with (ROOT/k).open(encoding="utf-8-sig") as src:
                self.assertEqual(len(list(csv.DictReader(src))),v["rows"])

    def test_reconstruct_selection_from_development(self):
        # No model predictions or review labels needed for this check.
        base_metrics=read(ROOT/"baseline.json")["scores"]["S+"]["development"]
        with (ROOT/"guard_dev.csv").open(encoding="utf-8-sig") as source:
            pool=[r for r in csv.DictReader(source) if int(r["folds_up"])==4 and
               all(float(r[x])<=base_metrics[x] for x in ("fp25","fp50")) and
               all(float(r[x])>=base_metrics[x] for x in ("tp25","tp50","sHit50")) and
               all(float(r[x])>base_metrics[x] for x in ("AP50","AP75","hit50"))]
        s=lock()
        self.assertEqual(len(pool),s["dev"]["feasible"])
        top=max(pool,key=lambda r:float(r['AP50']))
        loc=max([r for r in pool if r["epoch"]==top["epoch"]],key=lambda r:float(r['AP75']))
        self.assertEqual(int(top["epoch"]),s["weights"]["dense"]["epoch"])
        self.assertEqual(det_config(top),s["recipes"]["R"]["det"])
        self.assertEqual(det_config(loc),s["recipes"]["Loc"]["det"])
        with (ROOT/"contour_dev.csv").open(encoding="utf-8-sig") as source:
            winner=max((r for r in csv.DictReader(source) if int(r["folds_up"])==4),key=lambda r:float(r['miou']))
        self.assertEqual(s["recipes"]["R"]["mask"],dict(kind=winner["kind"],**{k:float(winner[k]) for k in ("weight","vote","bias")}))
        self.assertEqual(float(winner["miou"]),s["dev"]["segmentation"])

    def test_empty_and_protected(self):
        small=base([[0,0,20,20]],[.015])
        empty=base([],[])
        big=base([[220,220,460,460]],[.9])
        for a,b in [(empty,empty),(empty,big),(small,empty),(small,big)]:
            out=merge(a,b,context(a,b),**lock()["recipes"]["R"]["det"])
            self.assertEqual(protect(a,out,a["shape"]),len(a["boxes"]))
            np.testing.assert_array_equal(out['scores'],a['scores'])
    def test_coverage_budget(self):
        ref=base([[0,0,16,16]]+[[0,0,120,120]]*6,[.002]+[.0001]*6)
        extra=base([[150+125*(i%3),150+120*(i//3),230+125*(i%3),235+120*(i//3)] for i in range(6)],[.8]*6)
        r=merge(ref,extra,context(ref,extra),**lock()["recipes"]["R"]["det"])
        self.assertEqual(protect(ref,r,ref["shape"]),1)
        self.assertEqual(sum(r["boxes"][:,0]>=150),5)
        self.assertTrue((np.diff(r["scores"])<=0).all())
    def test_matching_ignore(self):
        d=base([[0,0,32,32]]*2,[.2,.9])
        gt=base([[0,0,32,32]],[1.])
        np.testing.assert_array_equal(match_one_image(d,gt),[-1,0])
        cm=confusion(np.array([[0,3,7]],np.uint8),np.array([[0,3,255]],np.uint8))
        self.assertEqual(cm.sum(),2)
        self.assertEqual(mask_scores(cm)[0],1.)

@unittest.skipUnless(DEFAULT.is_file() or WEIGHT.is_file(),"Requires the full or incremental weights")
class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=load_r() if DEFAULT.is_file() else from_delta()

    def test_integrity(self):
        self.assertEqual(self.net.spec,lock())
        self.assertFalse(self.net.training)
        self.assertFalse(any(p.requires_grad for p in self.net.parameters()))
        if DEFAULT.is_file():
            spec=read(DEFAULT.with_suffix(".sha256.json"))
            self.assertEqual(sum(p.numel() for p in self.net.parameters()),spec["parameters"])
        for k,record in self.net.spec["weights"].items():
            st=torch.load(ROOT/"增量"/record["path"],weights_only=True,map_location="cpu")
            for name,v in self.net.extra[k].state_dict().items():self.assertTrue(torch.equal(v.cpu(),st[name]))
    @unittest.skipUnless(WEIGHT.is_file() and DEFAULT.is_file(),"Comparison needs the original S+ bundle")
    def test_original_and_incremental_equivalence(self):
        full=from_delta("cpu")
        self.assertEqual(self.net.spec,full.spec)
        self.assertEqual(self.net.plus.selection,full.plus.selection)
        self.assertEqual(self.net.plus.original.config,full.plus.original.config)
        self.assertEqual(self.net.plus.original.base,full.plus.original.base)
        states=full.state_dict()
        self.assertEqual(self.net.state_dict().keys(),states.keys())
        for name,value in self.net.state_dict().items():self.assertTrue(torch.equal(value.cpu(),states[name]),name)

    @unittest.skipUnless(image_path(ids("validation")[0]).is_file(),"Needs validation images")
    def test_policies(self):
        ins=[preprocess(image_path(i),512) for i in ids("validation")[:4]]
        self.assertRaises(ValueError,self.net.compare,ins,[])
        self.assertRaises(ValueError,self.net.compare,ins,["R","R"])
        self.assertRaises(KeyError,self.net.compare,ins,["unlisted"])
        calls=[]
        hook=self.net.plus.original.student.backbone.register_forward_hook(lambda m,x,y:calls.append(len(x[0])))
        try:all_out=self.net.compare(ins,list(lock()["recipes"]))
        finally:hook.remove()
        self.assertEqual(calls,[4])
        direct=self.net(ins)
        before=self.net.compare(ins,["R"],compact=False)["R"]
        base_run=self.net.plus(ins,"S+")
        for i in range(4):
            a=all_out["S+"][i];b=all_out["R"][i]
            for k in ("class_present","class_probabilities","boxes","scores","labels","mask"):
                np.testing.assert_array_equal(b[k],direct[i][k])
                np.testing.assert_array_equal(b[k],before[i][k])
                np.testing.assert_array_equal(a[k],base_run[i][k])
            for ds in all_out.values():
                for k in ("class_present","class_probabilities"):np.testing.assert_array_equal(a[k],ds[i][k])
                protect(a,ds[i],a["mask"].shape)
            for k in ("boxes","scores","labels"):
                np.testing.assert_array_equal(a[k],all_out["Mask"][i][k])
                np.testing.assert_array_equal(b[k],all_out["Det"][i][k])
            np.testing.assert_array_equal(a["mask"],all_out["Det"][i]["mask"])
            np.testing.assert_array_equal(b["mask"],all_out["Mask"][i]["mask"])
            np.testing.assert_array_equal(b["mask"],all_out["Loc"][i]["mask"])

if __name__=="__main__":unittest.main(verbosity=2)

