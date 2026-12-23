"""Build the final course checkpoint and verify the bytes inside the archive."""
from pathlib import Path
import csv, hashlib, json, shutil, tempfile, zipfile
import torch

ROOT=Path.home()/"Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
HERE=Path(__file__).resolve().parent
COURSE=ROOT/"基线（不包括权重）/_train"
ABL=ROOT/"课程原图方法消融实验/含检测尺度的扩展消融"
RULES=ROOT/"三任务综合优化_单次前向"
BASE=HERE.parent/"epoch21_cloud_review/best_epoch21_model.pth"
PTH="epoch21_best_joint.pth"
TARGET=ROOT/"最优模型权重_第21轮_综合85.4258.zip"
EXPECTED_BASE="0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
SCALE="heads.detection.scales"
SEG="heads.segmentation.classifier.bias"
TKEY=["c5_weight","plant_bias","seg_bias","det_scale"]

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024**2),b""):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def score(row):
    return {"f1":float(row["macro_f1_100"])/100,"mAP50":float(row["mAP50_100"])/100,
            "mIoU":float(row["mIoU_100"])/100,"mean":float(row["mean_100"])/100,"images":int(row["n"])}

def prepare(stage):
    proto=json.loads((ABL/"output/protocol.json").read_bytes())
    assert sha(BASE)==EXPECTED_BASE==proto["base_sha256"]
    assert sha(RULES/"overall_rules.py")==proto["source_sha256"]["overall_rules.py"]
    assert proto["recipes"]["joint"]==json.loads((RULES/"output/selection.json").read_bytes())["selected"]
    with (ABL/"matrix_256.csv").open(encoding="utf-8-sig",newline="") as f:
        all_rows=[r for r in csv.DictReader(f) if r["split"]=="all"]
    champion=max(all_rows,key=lambda r:float(r["mean_100"]))
    assert [champion[k] for k in TKEY]==list("0011") and champion["inference"]=="1111"
    native,=[r for r in all_rows if [r[k] for k in TKEY]==list("0011") and r["inference"]=="0000"]
    scores={"joint":score(champion),"native":score(native)}
    original=torch.load(BASE,weights_only=True,map_location="cpu",mmap=True)
    assert original["epoch"]==20 and isinstance(original["args"],dict)
    state=original["model"].copy()
    if hasattr(original["model"],"_metadata"):state._metadata=original["model"]._metadata.copy()
    old_bias=state[SEG][0].item()
    state[SEG]=state[SEG].clone()
    state[SEG][0]-=1
    assert state[SCALE].tolist()==proto["original_scales"]
    state[SCALE]=state[SCALE]+state[SCALE].new_tensor(proto["scale_delta"])
    assert state[SCALE].tolist()==proto["edited_scales"]
    assert all(original["args"][k]==v for k,v in proto["settings"].items())
    about=dict(configuration="m-0011-1111",base_sha256=EXPECTED_BASE,
               native_epoch_0_based=20,metrics_scale="0-1",joint_recipe=proto["recipes"]["joint"],
               segmentation_parameter=SEG,background_index=0,background_delta=-1.,
               background_original=old_bias,background_edited=state[SEG][0].item(),
               detection_parameter=SCALE,detection_levels=["P3","P4","P5","P6","P7"],
               original_scales=proto["original_scales"],edited_scales=state[SCALE].tolist(),
               scale_delta=proto["scale_delta"],experiments=scores)
    package=dict(model=state,args=original["args"],epoch=original["epoch"],format=original["format"],
                 note="Epoch 21. Full edited model. The metrics field describes native inference; joint scores and the frozen inference recipe are in the experiment field.",
                 metrics=scores["native"],experiment=about)
    torch.save(package,stage/PTH)
    script=(RULES/"predict_optimized.py").read_text(encoding="utf-8-sig")
    assert script.startswith('"""')
    body=script[script.index('"""',3)+3:]
    (stage/"predict_optimized.py").write_text('"""Frozen single-pass VOC joint inference for epoch21_best_joint.pth."""'+body,encoding="utf-8")
    shutil.copyfile(RULES/"overall_rules.py",stage/"overall_rules.py")
    (stage/"output").mkdir();dump(stage/"output/selection.json",{"selected":about["joint_recipe"]})
    for name in ("backbone.py","model.py","data.py"):
        shutil.copyfile(COURSE/name,stage/name)
    (stage/"voc_heads").mkdir()
    for file in (COURSE/"voc_heads").glob("*.py"):shutil.copyfile(file,stage/"voc_heads"/file.name)
    manifest={**about,"checkpoint":PTH,"checkpoint_sha256":sha(stage/PTH),"model_state_entries":len(state),
              "changed_elements":{SEG:1,SCALE:5},"settings":proto["settings"],
              "rules_sha256":sha(stage/"overall_rules.py"),"source_protocol_sha256":sha(ABL/"output/protocol.json")}
    dump(stage/"manifest.json",manifest)
    shutil.copyfile(HERE/"readme.md",stage/"使用说明.md")
    return manifest

def archive_and_check():
    torch.set_num_threads(4)
    tempdir=Path(tempfile.mkdtemp(prefix="verified-",dir=HERE))
    stage=tempdir/"source";stage.mkdir()
    manifest=prepare(stage)
    candidate=tempdir/"candidate.zip"
    with zipfile.ZipFile(candidate,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for p in sorted(stage.rglob("*")):
            if p.is_file():archive.write(p,p.relative_to(stage).as_posix())
    checked=tempdir/"unpacked";checked.mkdir()
    with zipfile.ZipFile(candidate) as archive:
        for info in archive.infolist():archive.extract(info,checked)
    assert sha(checked/PTH)==manifest["checkpoint_sha256"]
    original=torch.load(BASE,map_location="cpu",weights_only=True,mmap=True)["model"]
    ck=torch.load(checked/PTH,map_location="cpu",weights_only=True,mmap=True)
    assert list(original)==list(ck["model"])
    changed={}
    for name,old in original.items():
        new=ck["model"][name]
        assert old.shape==new.shape and old.dtype==new.dtype
        if not torch.equal(new,old):
            changed[name]=int((new!=old).sum())
            if name==SEG:
                e=old.clone();e[0]-=1
            elif name==SCALE:e=old+old.new_tensor(manifest["scale_delta"])
            else:raise AssertionError(name)
            assert torch.equal(new,e),name
    assert changed==manifest["changed_elements"]
    for file in stage.rglob("*"):
        if file.is_file() and file.name!=PTH:assert sha(file)==sha(checked/file.relative_to(stage))
    receipt=dict(work_directory=str(tempdir),extracted_checkpoint=str(checked/PTH),candidate_archive=str(candidate),
        target=str(TARGET),archive_sha256=sha(candidate),archive_bytes=candidate.stat().st_size,
        pth_sha256=manifest["checkpoint_sha256"],state_entries=len(original),changed=changed)
    dump(HERE/"build_receipt.json",receipt)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)

if __name__=="__main__":archive_and_check()
