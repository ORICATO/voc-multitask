import json
import xml.etree.ElementTree as ET
from pictures import DATA, ROOT, VOC

REF_LOC=ROOT/"三任务综合优化_单次前向/权重编程消融实验/output"
EDIT_LOC=ROOT/"课程原图方法消融实验/含检测尺度的扩展消融/output"

def read_maps():
    result={}
    for split in ["hold","dev"]:
        for model,directory,prefix in [("base",REF_LOC,"original"),("best",EDIT_LOC,"seg")]:
            with (directory/(prefix+"_"+split+".jsonl")).open(encoding="utf-8-sig") as stream:
                for line,s in enumerate(stream,1):
                    row=json.loads(s)
                    item=result.setdefault(row["id"],{"split":split})
                    assert item["split"]==split and model not in item
                    item[model]=row
                    item[model+"_line"]=line
    assert len(result)==315 and all(x["base"]["class_labels"]==x["best"]["class_labels"] for x in result.values())
    return result

def xml_boxes(image_id,cls):
    path=DATA/"trainval_annotations"/(image_id+".xml")
    objects=ET.parse(path).getroot().findall("object")
    boxes=[]
    for o in objects:
        if o.findtext("name")==cls and o.findtext("difficult","0")=="0":
            coords=[int(float(o.findtext("bndbox/"+a))) for a in ("xmin","ymin","xmax","ymax")]
            boxes.append([coords[0]-1,coords[1]-1,coords[2],coords[3]])
    return boxes

def row_data(x,cls):
    i=VOC.index(cls)
    a,b=x["base"],x["best"]
    return dict(truth=a["class_labels"][i],B=a["cls"]["native"][i],J=a["cls"]["box_and_mask"][i],E=b["cls"]["box_and_mask"][i],
                p=b["class_probabilities"][i],box=max([0]+[s for s,c in zip(b["det"]["identity"],b["box_classes"]) if c==i+1]))
