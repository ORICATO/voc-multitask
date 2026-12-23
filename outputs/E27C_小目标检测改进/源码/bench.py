"""Paired latency sample on validation, one image at a time, no files written during timing."""
import time,torch
import numpy as np
from settings import ids,image_path,write,ROOT
from detect import load_detector,SmallDetector
from inference import preprocess

def run():
    model=load_detector()
    base=SmallDetector(model.student,None,model.base,None).eval()
    samples=[preprocess(image_path(i),512) for i in ids("validation")[:40]]
    nets={"C":base,"S":model}
    results={k:[] for k in nets}
    def sync():
        if torch.cuda.is_available():torch.cuda.synchronize()
    with torch.inference_mode():
        for i,batch in enumerate(samples):
            pair={}
            for key in ("CS" if i%2 else "SC"):
                sync();t=time.perf_counter()
                item=nets[key]([batch])[0]
                sync();elapsed=1000*(time.perf_counter()-t)
                if i>=6:results[key].append(elapsed)
                pair[key]=item
            for key in ["mask","class_probabilities","class_present"]:
                np.testing.assert_array_equal(pair["C"][key],pair["S"][key])
    out={k:dict(n=len(v),mean_ms=float(np.mean(v)),median_ms=float(np.median(v)),p90_ms=float(np.percentile(v,90))) for k,v in results.items()}
    out["gpu"]=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print(out);write(ROOT/"复核"/"运行耗时.json",out)
if __name__=="__main__":run()
