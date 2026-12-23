import json,torch,sys,hashlib,io,zipfile,csv
from pathlib import Path
import numpy as np
from PIL import Image
from predict import Predictor,DEFAULT
from protocol import ROOT,sha,read,DATA
from infer import inputs
from segment import final_prediction
from unified import numpy_record
from distill import RTFeatures
from ranker import features
torch.set_num_threads(4)
with torch.inference_mode():
    model=Predictor(device='cuda')
    n=model.model
    meta=read(DEFAULT.with_suffix('.json'))
    assert meta['sha256']==sha(DEFAULT)
    spec=read(ROOT/'recipe/recipe.json')
    assert all(model.pol[k]==v for k,v in spec.items())
    print(n.core.backbone.stem,n.core.backbone.stages[1].downsample)
    def num(mod):return sum(t.numel() for t in mod.parameters())
    count={k:num(m) for k,m in n.core.named_children()}
    count.update({k:num(m) for k,m in n.extra.items()})
    assert sum(count.values())==meta['parameters']==94412659
    depths=[len(stage.blocks) for stage in n.core.backbone.stages]
    log={}
    def sizes(t):
        if isinstance(t,torch.Tensor):return list(t.shape)
        if isinstance(t,(tuple,list)):return [sizes(i) for i in t]
        return type(t).__name__
    def grab(key):
        def hook(mod,inp,out):
            log.setdefault(key,[]).append({'input':sizes(inp),'output':sizes(out)})
        return hook
    keys=['core.backbone','core.backbone.stem','core.cls','core.cls.map','core.seg','core.seg.mix','core.det','core.det.cls','core.det.loc','extra.fine','extra.fine.reg','extra.roi','extra.roi.mix','extra.roi.reduce','extra.roi.edges','extra.roi.classify']
    for k in keys:n.get_submodule(k).register_forward_hook(grab(k))
    for i in range(3):n.core.det.merge[i].register_forward_hook(grab(f'P{i+3}'))
    sid='2010_001908'
    f=DATA/'trainval/trainval_images'/(sid+'.jpg')
    x,v,g=inputs([np.array(Image.open(f).convert('RGB'))],model.side,'cuda')
    out=n(x,v,g)
    assert len(log['core.backbone'])==1
    r=numpy_record(out[0])
    q=final_prediction(r,model.pol,'cuda')
    cls=next(row for row in csv.DictReader((ROOT/'validation/class_probabilities.csv').open(encoding='utf-8-sig')) if row['id']==sid)
    from protocol import NAMES
    y=np.array([float(cls[k]) for k in NAMES])
    with zipfile.ZipFile(ROOT/'validation/predictions.zip') as z:
        mask=np.array(Image.open(io.BytesIO(z.read('predictions/segmentation/'+sid+'.png'))))
    print('dims',log['core.det']['x'] if False else log['core.det'][0]['output'],log['extra.fine'][0]['output'],log['extra.roi'][0]['output'])
    info=dict(filename=DEFAULT.name,sha256=meta['sha256'],device='cuda',sample=sid,geometry=g,backbone_calls=len(log['core.backbone']),depths=depths,parameters=count,policy=spec,trees=len(model.pol['trees']),rank_features=features(r,.45)[1].shape[-1],native_roi_counts=np.bincount(r['source'],minlength=2).tolist(),final_count=len(q['det']),display=q['det'][q['det'][:,5]>=.5].tolist(),probability={k:float(p) for k,p in zip(NAMES,q['prob']) if p>=.62},mask_shape=mask.shape,mask_pixels_changed_vs_saved_cuda=int((q['mask']!=mask).sum()),max_probability_change_vs_saved_cuda=float(abs(q['prob']-y).max()),outputs=log)
    teacher=RTFeatures().cuda()
    # Separate shape check on a training image to avoid using validation for teacher processing.
    ti=(ROOT/'splits/train_ids.txt').read_text('utf-8-sig').split()[0]
    tx=inputs([np.array(Image.open(DATA/'trainval/trainval_images'/(ti+'.jpg')).convert('RGB'))],576,'cuda')[0]
    info.update(teacher_training_example=ti,teacher_shapes=sizes(teacher(tx)),teacher_params_requiring_grad=sum(p.numel() for p in teacher.parameters() if p.requires_grad))
    print({k:v for k,v in info.items() if k not in ('outputs','policy')})
    Path(__file__).with_name('gpu.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),'utf8')

