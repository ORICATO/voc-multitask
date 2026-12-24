"""Small deterministic tests of the metrics, coordinates and development boundary."""
import numpy as np
from protocol import outer,split,load,targets,ROOT,WORK,idsha,sha
from metrics import pairs,match,ap,ious,f1,confusion,report
def tests():
    train,val=outer()
    assert len(set(train)&set(val))==0
    folds=[]
    for f in range(4):
        fit,dev=split(f)
        assert not set(fit)&set(dev) and set(fit+dev)==set(train)
        assert (targets(dev)>0).sum(0).min()>=10
        folds.extend(dev)
    assert sorted(train)==sorted(folds)
    # The second prediction can still match GT2 after GT1 is locked.
    gt=np.array([[0,0,10,10],[3,0,13,10]]),np.array([1,1])
    det=np.array([[0,0,10,10,1,.9],[1,0,11,10,1,.8],[0,0,10,10,1,.6],[0,0,10,10,0,.5]])
    assert match(det,gt).tolist()==[0,1,-1,-1] and match(det,gt,legacy=True).tolist()==[0,-1,-1,-1]
    d=np.array([[0,0,6,6,0,.84]])
    g=(np.array([[0,0,3,6]]),np.array([0]))
    assert match(d,g).tolist()==[0] and match(d,g,.50001).tolist()==[-1]
    a,_=ap(np.array([.88,.75,.9,.42]),np.array([0]*4),np.array([1,0,0,1],bool),[2]*20)
    assert a[0]==.5
    m=confusion(np.array([[0,0,1],[0,2,2]],np.uint8),np.array([[255,0,1],[1,0,255]],np.uint8))
    assert m.sum()==4 and np.allclose(ious(m)[:3],[1/3,.5,0]) and np.isnan(ious(m)[3:]).all()
    assert np.allclose(f1(np.array([[1,1],[0,0],[1,1]],bool),np.array([[0,1],[1,-1],[1,-1]])),[2/3,2/3])
    from uncertainty import distribution
    labels=targets(train[:40]);rng=np.random.default_rng(42)
    testp=rng.random(labels.shape)>.75
    truth=[gt for _ in range(40)]
    pred=[det*[1,1,1,1,1,rng.uniform(.25,1.)] for _ in range(40)]
    mats=rng.integers(10,100,(40,21,21))
    sample=distribution(labels,testp,truth,pred,mats,draws=8,seed=345)
    mult=np.random.default_rng(345).multinomial(40,[1/40]*40,size=8)
    for row,w in zip(sample,mult):
        indexes=np.repeat(np.arange(len(w)),w)
        q=report(labels[indexes],testp[indexes],[truth[i] for i in indexes],[pred[i] for i in indexes],mats[indexes])
        assert np.allclose(row,[q[k] for k in ('F1','AP50','mIoU','mean')])
    print("SPLITS, MATCHING, MACRO F1, MASK, AP AND BOOTSTRAP TESTS PASSED")
if __name__=='__main__':tests()
