"""Read the actual exported TXT, XML and PNG files for the 315 validation IDs."""
import argparse,zipfile,io,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
import numpy as np
from settings import ROOT,ids,NAMES,digest,annotation,write,read
from protocol import foreground,seg_target
from val_metrics import ap_for_boxes
from voc_kd_inputs.metrics import macro_f1,mean_iou

def unpack(content):
    labels=[];boxes=[];scores=[]
    xml=ET.fromstring(content)
    for obj in xml.findall("object"):
        x1,y1,x2,y2=[int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
        labels.append(NAMES.index(obj.findtext("name"))+1)
        scores.append(float(obj.findtext("confidence")))
        boxes.append([x1-1,y1-1,x2,y2])
    return {"labels":np.array(labels,dtype=int),"scores":np.array(scores),"boxes":np.array(boxes,dtype=float).reshape(-1,4)}
def run(a):
    val=ids("validation")
    record=read(a.folder/"manifest.json")
    assert record["ids_sha256"]==digest(ROOT/"validation_ids.txt")
    assert record["n_images"]==record["backbone_images"]==len(val)==315
    assert record["package_sha256"]==digest(a.folder/"predictions.zip")
    expected=read(ROOT/"评估"/"final.json")
    assert record["weights_sha256"]==expected["checkpoint"]
    reference=expected["scores"][record["recipe"]]["validation"]
    with zipfile.ZipFile(a.folder/"predictions.zip") as z:
        assert len(z.namelist())==len(set(z.namelist()))==650 and z.testzip() is None
        pred=[]
        for c in NAMES:
            txt=z.read("predictions/classification/"+c+"_predictions.txt").decode("utf-8-sig")
            rows=[s.split() for s in txt.splitlines() if s.strip()]
            assert val==[k for k,v in rows]
            pred.append([int(v) for k,v in rows])
        assert np.isin(pred,[-1,1]).all()
        f1=macro_f1(np.array(pred).T==1,foreground(val))
        det=[];gt=[];masks=[];targets=[]
        for sid in val:
            p=unpack(z.read("predictions/detection/"+sid+".xml"))
            assert len(p["scores"])<=100
            det.append(p);gt.append(annotation(sid))
            targets.append(seg_target(sid))
            with Image.open(io.BytesIO(z.read("predictions/segmentation/"+sid+".png"))) as f:
                masks.append(np.array(f,dtype=np.uint8))
            assert masks[-1].shape==targets[-1].shape and masks[-1].max()<=20
    iou,_=mean_iou(masks,targets)
    ap=ap_for_boxes(det,gt,unmatched=True).mean()
    mean=(f1+ap+iou)/3
    np.testing.assert_allclose([f1,ap,iou,mean],[reference[k] for k in ("macro_f1","integer_AP50","mIoU","integer_mean")],rtol=0.,atol=1.e-10)
    r=dict(**record,classification_files=20,detection_files=315,mask_files=315,F1=f1,AP50_XML=ap,mIoU=iou,integer_mean=mean)
    write(ROOT/"评估"/"XML复验.json",r);print(r)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    run(p.parse_args())

