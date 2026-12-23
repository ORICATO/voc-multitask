"""Paired batch-one measurement. Excludes input loading and file writes."""
import time,torch,numpy as np
from settings import ROOT,ids,image_path,write
from inference import preprocess
from plus import load_plus
def run():
    model=load_plus()
    colors=["S","S+","Loc","Lite"]
    runs={k:[] for k in colors}
    def sync():
        if torch.cuda.is_available():torch.cuda.synchronize()
    with torch.inference_mode():
        for i,sid in enumerate(ids("validation")[:56]):
            batch=[preprocess(image_path(sid),512)]
            for k in colors[i%4:]+colors[:i%4]:
                sync();t=time.perf_counter()
                if k=="S":item=model.original(batch)[0]
                else:item=model(batch,k)[0]
                sync();elapsed=1000*(time.perf_counter()-t)
                if i>=8:runs[k].append(elapsed)
    report={k:dict(n=len(v),mean_ms=float(np.mean(v)),median_ms=float(np.median(v)),p90_ms=float(np.percentile(v,90))) for k,v in runs.items()}
    report["platform"]=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print(report)
    write(ROOT/"评估"/"latency.json",report)
if __name__=="__main__":run()
