"""Re-score the three actual validation archives from the frozen 315-image predictions. No network use."""
import io,xml.etree.ElementTree as ET,zipfile,tempfile,os
from pathlib import Path
import numpy as np
from PIL import Image
from settings import ROOT,WORK,ids,digest,NAMES,annotation,read,write
from protocol import foreground,seg_target
from voc_kd_inputs.metrics import mean_iou,macro_f1
from val_metrics import ap_for_boxes
from paired import load,OUT
from run_combo3 import export_image
def parse(body):
    b=[];c=[];s=[]
    for obj in ET.fromstring(body).findall("object"):
        x,y,m,n=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        b.append([x-1,y-1,m,n]);c.append(NAMES.index(obj.findtext('name'))+1);s.append(float(obj.findtext('confidence')))
    return dict(boxes=np.array(b,float).reshape(-1,4),labels=np.array(c,int),scores=np.array(s))
def run():
    ids315=ids("validation")
    assert len(set(ids315))==315 and not set(ids315)&set(ids('train'))
    desc=read(OUT/'scores.json')
    assert desc['ids_hash']==digest(ROOT/'validation_ids.txt') and desc['n']==315
    truth=[annotation(n) for n in ids315]
    tags=foreground(ids315)
    masks=[seg_target(i) for i in ids315]
    dest=ROOT/"验证集预测"
    dest.mkdir(exist_ok=True,parents=True)
    records={}
    for mode in ('A','B','C'):
        d=load(mode)
        ref=desc['scores'][mode]['validation']
        output=dest/(mode+"_验证集315.zip")
        omitted=0
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)/'predictions'
            for sub in ('detection','classification','segmentation'):(folder/sub).mkdir(parents=True)
            for i,n in enumerate(ids315):
                with Image.open(OUT/"masks"/mode/(n+'.png')) as im:p=np.array(im,dtype=np.uint8)
                omitted+=export_image(folder,n,truth[i]['shape'],dict(**d['det'][i],mask=p))
            for j,c in enumerate(NAMES):
                lines=''.join(f"{n} {1 if d['cl'][i,j] else -1}\n" for i,n in enumerate(ids315))
                (folder/"classification"/(c+"_predictions.txt")).write_text(lines,encoding="utf-8",newline="\n")
            with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():z.write(f,f.relative_to(Path(work)).as_posix())
        with zipfile.ZipFile(output) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==650
            labels=[]
            for c in NAMES:
                items=[line.split() for line in z.read("predictions/classification/"+c+"_predictions.txt").decode("utf8").splitlines()]
                assert [n for n,_ in items]==ids315 and all(v in ('1','-1') for n,v in items)
                labels.append([int(v)>0 for n,v in items])
            det=[];seg=[]
            for i,n in enumerate(ids315):
                row=parse(z.read("predictions/detection/"+n+".xml"))
                assert len(row['scores'])<=100
                det.append(row)
                with Image.open(io.BytesIO(z.read("predictions/segmentation/"+n+".png"))) as im:s=np.array(im)
                assert s.shape==masks[i].shape and s.max()<=20
                seg.append(s)
            f1=macro_f1(np.array(labels).T,tags)
            ap=ap_for_boxes(det,truth,unmatched=True).mean()
            miou,_=mean_iou(seg,masks)
            mean=(f1+ap+miou)/3
            np.testing.assert_allclose([f1,ap,miou,mean],[ref[k] for k in ("macro_f1","integer_AP50","mIoU","integer_mean")],rtol=0.,atol=1.e-10)
            records[mode]=dict(sha256=digest(output),omitted=omitted,n_images=315,n_files=650,F1=f1,AP50=ap,mIoU=miou,mean=mean)
            print(mode,records[mode],flush=True)
    write(OUT/'验证集导出核验.json',records)
if __name__=="__main__":run()
