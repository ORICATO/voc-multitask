"""Fixed, no-retuning follow-up for general7 and general7b physical head edits."""
import contextlib
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOC_RUN_ROOT", "/workspace/voc_epoch21_verify_20261204"))
HISTORY = ROOT / "clean_plant3_20261205"
STUDY = Path(os.environ.get("PHASE8_STUDY", HISTORY / "overall5_20261205_082808_4i1vcyo_"))
STAGES = {
    "a": Path(os.environ.get("PHASE8_A", HISTORY / "general7_20261205_092804_y4pqulyj")),
    "b": Path(os.environ.get("PHASE8_B", HISTORY / "general7b_20261205_094632_g3u598xg")),
}
WEIGHTS = Path(os.environ.get("PHASE8_ORIGINAL", ROOT / "best_epoch21_model.pth"))
OUT = HERE / "output"
METRICS = ("macro_f1", "mAP50", "mIoU", "mean")
EXPECTED_EDITORS = {"a":"4e8ea84a86d03932f5db7eec7c152f862800f1258020b0f7f4a32e322d2fb69a", "b":"f71b7ec7f77aabe029a05fb2a610a27bdf32c6db17485323251c5d456ac0cd5a"}
SINGLES = {"cls_bias": ("bias_full", ("heads.classification.classifier.bias",)),
           "seg_bias": ("bias_full", ("heads.segmentation.classifier.bias",)),
           "cls_direction": ("direction_full", ("heads.classification.classifier.weight", "heads.classification.classifier.bias")),
           "det_scales": ("direction_full", ("heads.detection.scales",))}


def load(p):
    return json.loads(p.read_bytes())


def save(name, value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def get_editor(stage):
    src = STAGES[stage]/"editor7.py"
    spec = importlib.util.spec_from_file_location("param_editor_"+stage, src)
    editor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(editor)
    return editor


def make_loader(ev,ids,cfg):
    ds=ev.VOCMultiTask(ev.DATA, ids, train=False, canvas=cfg["canvas"], with_original=True)
    return ev.DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,collate_fn=ev.collate)


def sparse_row(row,base):
    # Native baseline subtables provide context for smaller per-candidate evidence.
    result={"id":row["id"]}
    for key,value in row.items():
        if key=="id" or value==base[key]:
            continue
        if isinstance(value,dict):
            result[key]={name:v for name,v in value.items() if v!=base[key][name]}
        else:
            result[key]=value
    return result


def merge(row,patch):
    result=dict(row)
    assert row["id"]==patch["id"]
    for key,val in patch.items():
        result[key]=({**row[key],**val} if isinstance(val,dict) else val)
    return result


def read_rows(tag,split):
    with gzip.open(OUT/"records"/f"{tag}_{split}.jsonl.gz","rt",encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def run_split(ev,model,cfg,ids,grid,patches,split):
    params=dict(model.named_parameters())
    keys=sorted({key for patch in patches.values() for key in patch})
    source={key:params[key].detach().cpu().clone() for key in keys}
    weights={name:{key:(source[key]+patch[key] if key in patch else source[key]).cuda() for key in keys} for name,patch in patches.items()}
    assert all(key.startswith("heads.") for key in keys)
    seen=[]
    with contextlib.ExitStack() as stack:
        streams={n:stack.enter_context(gzip.open(OUT/"records"/f"{n}_{split}.jsonl.gz","wt",encoding="utf-8",compresslevel=3)) for n in patches}
        for i,(images,_,geos,samples) in enumerate(make_loader(ev,ids,cfg)):
            features=model.backbone(images.float().cuda())
            base=[]
            for name in patches:
                for key in keys:
                    params[key].copy_(weights[name][key])
                outputs=model.heads(features,geos)
                items=model.heads.predict(outputs,geos,class_threshold=cfg["class_threshold"],score_threshold=cfg["score_threshold"],nms_iou=cfg["nms_iou"])
                for j,(item,geo,sample) in enumerate(zip(items,geos,samples,strict=True)):
                    row=ev.record(item,sample,outputs["segmentation"][j],geo,grid)
                    row["cls"]["native"]=(item["class_probabilities"]>=cfg["class_threshold"]).cpu().tolist()
                    if name=="identity":
                        base.append(row)
                        saved=row
                    else:
                        saved=sparse_row(row,base[j])
                    streams[name].write(json.dumps(saved,separators=(",",":"),allow_nan=False)+"\n")
                del outputs,items
            seen.extend(s["image_id"] for s in samples)
            print("ALL_VARIANTS_BATCH",split,i+1,len(seen),flush=True)
    assert seen==ids
    for key in keys:
        params[key].copy_(source[key])


@torch.inference_mode()
def main():
    sys.path.insert(0,str(STUDY))
    import overall5 as ev
    ev.OUT=OUT
    OUT.mkdir(exist_ok=False)
    (OUT/"records").mkdir()
    locked=load(STUDY/"output/selection.json")["selected"]
    recipes={"native":{**ev.IDENTITY,"cls":"native"},"plant_assist":ev.IDENTITY,"joint":locked}
    grid={k:["identity",v] for k,v in locked.items()}
    src_hash={k:ev.sha(d/"editor7.py") for k,d in STAGES.items()}
    assert src_hash==EXPECTED_EDITORS
    assert ev.sha(STUDY/"output/selection.json")=="0920b60b5e3b9fc4872cbd144da85f0b2aee3d52e26031269c4c2d3f069292f8"
    assert ev.sha(WEIGHTS)=="0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
    editors={k:get_editor(k) for k in STAGES}
    names=["identity"]+["a_"+c for c in editors['a'].GRID if c!="identity"]+["a_single_"+c for c in SINGLES]+["b_"+c for c in editors['b'].GRID if c!="identity"]
    history={k:load(d/"output/selection.json")["development"] for k,d in STAGES.items()}
    prot={k:load(d/"output/protocol.json") for k,d in STAGES.items()}
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    weights=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    assert weights['epoch']==20
    cfg=weights['args']
    train,order=ev.split_ids(ev.DATA,cfg["seed"],cfg["train_ratio"])
    split=load(Path(os.environ.get('PHASE8_SPLIT',ev.SPLIT_FILE)))
    splits={s:split[s] for s in ("dev","hold")}
    for stage,proto in prot.items():
        assert proto['train_ids']==train and proto['official_order']==order
        assert all(proto[s+"_ids"]==v for s,v in splits.items())
        assert list(editors[stage].GRID)==proto['candidates']
        assert proto['source_sha256']['overall5.py']==ev.sha(STUDY/'overall5.py') and proto['source_sha256']['overall_rules.py']==ev.sha(STUDY/'overall_rules.py')
    assert len(set(train))==len(train)==1258 and set(train).isdisjoint(order) and set(order)==set(splits['dev']+splits['hold']) and len(set(order))==315
    save('protocol.json',dict(started_utc=ev.now(),methods=names,recipes=recipes,classes=ev.VOC_CLASSES,original_sha=ev.sha(WEIGHTS),
        editor_sha=src_hash,source_sha=ev.sha(Path(__file__)),reference={k:{n:ev.sha(d/'output'/n) for n in ('selection.json','fit_diagnostics.json','protocol.json')} for k,d in STAGES.items()},
        official_order=order, dev_ids=splits['dev'],hold_ids=splits['hold'],train_ids=train,precision='FP32',gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        design='Fixed alternatives and four full-strength task components; all heads evaluated physically using shared frozen backbone outputs. No selection.'))
    model=ev.MultiTaskModel(ev.build_backbone(None,pretrained=False),ev.MultiTaskHeads());model.load_state_dict(weights['model'],strict=True);del weights
    model.float().cuda().eval().requires_grad_(False)
    patches={'identity':{}}
    for stage,editor in editors.items():
        basis,diag=editor.fit(model,make_loader(ev,train,cfg),'cuda')
        stored=load(STAGES[stage]/'output/fit_diagnostics.json')
        assert diag['train_ids']==stored['train_ids']==train and diag['n_train']==len(train)
        assert diag['seg_confusion_rows_truth']==stored['seg_confusion_rows_truth']
        same = json.loads(json.dumps(diag,allow_nan=False))==stored
        print('FIT_REPRODUCTION',stage,'exact_diagnostics',same,flush=True)
        save('fit_'+stage+'.json',diag)
        for candidate in editor.GRID:
            if candidate!='identity':
                patches[stage+'_'+candidate]=editor.make_delta(model,basis,candidate)
        if stage=='a':
            for c,(source,keys) in SINGLES.items():
                patches['a_single_'+c]={k:patches['a_'+source][k] for k in keys}
        del basis
    assert list(patches)==names
    torch.save(patches,OUT/'patches.pt')
    for s,ids in splits.items():
        run_split(ev,model,cfg,ids,grid,patches,s)
    base={s:read_rows('identity',s) for s in splits}
    result={};dev_drift={}
    for name in names:
        bys={s:(bs if name=='identity' else [merge(r,p) for r,p in zip(bs,read_rows(name,s),strict=True)]) for s,bs in base.items()}
        ind={r['id']:r for s in splits for r in bys[s]}
        bys['all']=[ind[i] for i in order]
        result[name]={s:{mode:ev.scores(rows,recipe) for mode,recipe in recipes.items()} for s,rows in bys.items()}
        stage,k=(name.split('_',1) if name!='identity' else ('a','identity'))
        if k in history[stage]:
            dev_drift[name]={m:result[name]['dev']['joint'][m]-history[stage][k][m] for m in METRICS}
        print('SCORES',name,result[name]['all']['joint']['mean'],flush=True)
    file_sha={str(p.relative_to(OUT)):ev.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    save('summary.json',dict(finished_utc=ev.now(),scores=result,dev_drift=dev_drift,artifacts=file_sha))
    print('PHASEA8_DONE',len(result),len(order),flush=True)

if __name__=='__main__':
    main()
