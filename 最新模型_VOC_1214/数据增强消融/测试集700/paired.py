"""Use the same 2000 image-level resamples for all groups and outputs."""
from score_test import (BASE,ARCH,OUT,KEYS,METRIC_NAMES,DATA,image_rows,read,sha,table,reference,
                        distribution,read_export,confusion,np)
from audit import bootstrap75

def main():
    exports=read(BASE/'exported.json')
    entries=image_rows()
    ids=[r['id'] for r in entries]
    shapes=[(int(r['height']),int(r['width'])) for r in entries]
    y,gt,masks,_=reference(DATA.parent/'VOC700训练集.zip',ids,shapes)
    rows=[]
    for key,label in OUT.items():
        draws={}
        for g in 'ABC':
            loc=BASE/g/key
            assert sha(loc.parent/'manifest.json')==exports[g]
            assert sha(loc/'predictions.zip')==read(loc.parent/'manifest.json')['predictions'][key]
            p,d,ms=read_export(loc/'predictions.zip',ids,shapes)
            cm=np.stack([confusion(b,a) for b,a in zip(ms,masks,strict=True)])
            basic=distribution(y,p,gt,d,cm)
            draws[g]=np.column_stack((basic[:,:2],bootstrap75(gt,d),basic[:,2:]))
            if g=='C' and key=='full':
                original=read(ARCH/'assessment.json')['bootstrap']['percentile_95']['mean']
                assert np.allclose(np.quantile(basic[:,-1],[.025,.975]),original,atol=1.e-10,rtol=0.)
            del ms,cm
        for a,b in ('BA','CB','CA'):
            left=read(BASE/a/key/'scores.json')
            right=read(BASE/b/key/'scores.json')
            bounds=np.quantile((draws[a]-draws[b])*100,[.025,.975],axis=0)
            for i,k in enumerate(KEYS):
                rows.append(dict(输出=label,比较=a+' − '+b,指标=METRIC_NAMES[i],差值百分点=f"{100*(left[k]-right[k]):+.4f}",
                                 下限=f'{bounds[0,i]:+.4f}',上限=f'{bounds[1,i]:+.4f}',配对重采样次数=2000))
            print(rows[-1],flush=True)
    table(BASE/'配对区间.csv',rows)
if __name__=='__main__':main()
