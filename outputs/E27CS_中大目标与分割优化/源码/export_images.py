"""Prediction only. Accept an explicit image directory and ID list, without annotations."""
from pathlib import Path
import argparse,zipfile,re
from settings import NAMES,digest,write
from inference import preprocess
from plus import DEFAULT,load_plus
from run_combo3 import export_image

def export(net,names,folder,dest,recipe):
    root=dest/"predictions"
    dest.mkdir(exist_ok=False,parents=True)
    root.mkdir()
    for k in ("classification","detection","segmentation"):
        (root/k).mkdir()
    omitted=0
    labels=[]
    seen=[]
    hook=net.original.student.backbone.register_forward_hook(lambda m,x,y:seen.append(len(x[0])))
    try:
        for i in range(0,len(names),4):
            chunk=names[i:i+4]
            batch=[preprocess(folder/(j+".jpg"),512) for j in chunk]
            output=net(batch,recipe)
            for sid,record in zip(chunk,output,strict=True):
                omitted+=export_image(root,sid,record["mask"].shape,record)
                labels.append(record["class_present"])
            if i%128==0:print("export",len(labels),"/",len(names),flush=True)
    finally:hook.remove()
    assert sum(seen)==len(names)==len(labels)
    for j,key in enumerate(NAMES):
        text="".join(f"{sid}  1\n" if y[j] else f"{sid} -1\n" for sid,y in zip(names,labels,strict=True))
        (root/"classification"/(key+"_predictions.txt")).write_text(text,encoding="utf-8",newline="\n")
    with zipfile.ZipFile(dest/"predictions.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    with zipfile.ZipFile(dest/"predictions.zip") as z:
        assert len(z.namelist())==2*len(names)+20 and z.testzip() is None
    return dict(n_images=len(names),recipe=recipe,skipped_degenerate_boxes=omitted,
            backbone_images=sum(seen),batches=len(seen),package_sha256=digest(dest/"predictions.zip"))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",type=Path,default=DEFAULT)
    p.add_argument("--ids",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--recipe",choices=("S+","Loc","Balance","Lite","S"),default="S+")
    a=p.parse_args()
    names=a.ids.read_text(encoding="utf-8-sig").split()
    if not names or len(set(names))!=len(names) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+",i) and (a.images/(i+".jpg")).is_file() for i in names):
        p.error("Expected unique IDs for existing JPEGs")
    info=export(load_plus(a.full),names,a.images,a.output,a.recipe)
    info.update(weights_sha256=digest(a.full),ids_sha256=digest(a.ids))
    write(a.output/"manifest.json",info)
    print(info)

