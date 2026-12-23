"""Use real spatial features and VOC boxes for calibration and development diagnostics."""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image, ImageDraw


def area_grid(geometry, height, width, boxes):
    """Fraction of each cell covered by the exact union of canvas-coordinate rectangles."""
    hh,ww=geometry.canvas_size
    sx,sy=width/ww,height/hh
    values=np.asarray(boxes,dtype=float).reshape(-1,4).copy()
    values[:,(0,2)]*=sx
    values[:,(1,3)]*=sy
    grid=np.zeros((height,width),np.float64)
    if not len(values):
        return torch.from_numpy(grid).float()
    # Sweep nonoverlapping x slabs, merging vertical intervals inside each slab.
    xs=sorted(set(np.clip(values[:,[0,2]].ravel(),0,width)))
    xx=np.arange(width); yy=np.arange(height)
    for x0,x1 in zip(xs,xs[1:]):
        active=values[(values[:,0]<x1)&(values[:,2]>x0)]
        cover=np.zeros(height)
        end=0.
        for y0,y1 in sorted((max(0.,b[1]),min(float(height),b[3])) for b in active):
            start=max(end,y0)
            if y1>start:
                cover+=np.clip(np.minimum(yy+1,y1)-np.maximum(yy,start),0,1)
            end=max(end,y1)
        grid+=cover[:,None]*np.clip(np.minimum(xx+1,x1)-np.maximum(xx,x0),0,1)
    return torch.from_numpy(grid).float()


def regions(sample,height,width,device):
    g=sample["geometry"]
    x,y=g.pad_xy
    h,w=g.resized_size
    valid=area_grid(g,height,width,[[x,y,x+w,y+h]])
    boxes=sample["boxes"][sample["labels"]==16].numpy()
    roi=area_grid(g,height,width,boxes).minimum(valid)
    return valid.to(device),roi.to(device)


def pool(t,mask):
    return (t*mask).sum(dim=(-2,-1))/mask.sum().clamp_min(1e-10)


def matched_background(roi,valid):
    # Use the nearest spatially translated, disjoint target shape if it fits;
    # otherwise grow an equal-area background patch from the same centre.
    bg=(valid-roi).clamp(min=0)
    requested=float(roi.sum())
    if requested==0 or float(bg.sum())+1e-6<requested:
        return None
    r=roi.cpu().numpy(); b=bg.cpu().numpy()
    h,w=r.shape
    offsets=sorted(((dy,dx) for dy in range(-h+1,h) for dx in range(-w+1,w) if dx or dy),
                   key=lambda a:(a[0]*a[0]+a[1]*a[1],a))
    for dy,dx in offsets:
        rr=np.roll(r,(dy,dx),(0,1))
        if dy>0: rr[:dy]=0
        if dy<0: rr[dy:]=0
        if dx>0: rr[:,:dx]=0
        if dx<0: rr[:,dx:]=0
        if abs(rr.sum()-requested)<1e-5 and (rr<=b+1e-7).all() and not np.any((rr>0)&(r>0)):
            return torch.from_numpy(rr).to(roi)
    yy,xx=np.indices((h,w))
    cy,cx=(np.sum(yy*r)/requested,np.sum(xx*r)/requested)
    order=np.argsort(((yy-cy)**2+(xx-cx)**2).ravel(),kind="stable")
    target=np.zeros(h*w,dtype=np.float32); remaining=requested
    for j in order:
        target[j]=min(b.ravel()[j],remaining)
        remaining-=target[j]
        if remaining<=1e-7: break
    return torch.from_numpy(target.reshape(h,w)).to(roi)


def figure(data, sample, field, out):
    iid=sample["image_id"]
    with Image.open(Path(data)/"trainval/trainval_images"/(iid+".jpg")) as f:
        image=f.convert("RGB")
    g=sample["geometry"]; left,top=g.pad_xy; rh,rw=g.resized_size
    array=field.detach().cpu().numpy()
    # Diverging map centred at logit zero. Fixed labels and per-image scale.
    scale=max(float(np.abs(array).max()),1)
    z=np.clip(array/scale,-1,1)
    heat=np.stack([255*(1-np.maximum(-z,0)),255*(1-np.abs(z)),255*(1-np.maximum(z,0))],axis=2).astype("uint8")
    colored=Image.fromarray(heat).resize(tuple(reversed(g.canvas_size)),Image.Resampling.NEAREST)
    colored=colored.crop((left,top,left+rw,top+rh)).resize(image.size,Image.Resampling.NEAREST)
    overlay=Image.blend(image,colored,.65); reference=image.copy()
    for panel in (reference,overlay):
        draw=ImageDraw.Draw(panel)
        for box in sample["original_boxes"][sample["original_labels"]==16].tolist():
            draw.rectangle(tuple(box),outline=(255,200,0),width=2)
    pic=Image.new("RGB",(2*image.width,image.height+28),"white")
    pic.paste(reference,(0,28)); pic.paste(overlay,(image.width,28))
    ImageDraw.Draw(pic).text((3,4),f"{iid}   GT plant | C5 logits: red positive, blue negative; scale +/-{scale:.1f}",fill="black")
    fp=out/"fn_images"/(iid+".jpg"); fp.parent.mkdir(exist_ok=True,parents=True); pic.save(fp,quality=88)


@torch.inference_mode()
def diagnose(model,cfg,data,dev_ids,out,device):
    from data import VOCMultiTask,collate
    from torch.utils.data import DataLoader
    ds=VOCMultiTask(data,dev_ids,train=False,canvas=cfg["canvas"],with_original=True)
    head=model.heads.classification
    weight=head.classifier.weight[15]; bias=head.classifier.bias[15]
    errors=[]; rows=[]; worst=0.
    for images,_,geometry,samples in DataLoader(ds,batch_size=8,collate_fn=collate):
        features=model.backbone(images.to(device)); c4,c5=features[-2:]
        logits=head(c5,geometry)[:,15]
        maps=torch.einsum("bchw,c->bhw",c5,weight)+bias
        for j,sample in enumerate(samples):
            field=maps[j]; valid,roi=regions(sample,*field.shape,device)
            z=float(logits[j]); rec=float(pool(field,valid))
            worst=max(worst,abs(rec-z))
            y=int(sample["class_labels"][15])
            row={"id":sample["image_id"],"label":y,"image_logit":z,"reconstructed":rec}
            if roi.sum()>0:
                row["inside"]=float(pool(field,roi))
                outside=valid-roi
                row["outside"]=float(pool(field,outside)) if outside.sum()>0 else None
                ctl=matched_background(roi,valid)
                row["matched_background"]=float(pool(field,ctl)) if ctl is not None else None
            if y==1 and z<0:
                assert "inside" in row
                errors.append(row); figure(data,sample,field,out)
            rows.append(row)
    assert worst<1e-4 and len(errors)==7,(worst,len(errors))
    count=sum(r["inside"]>=0 for r in errors)
    stage="C5" if 2*count>=len(errors) else None
    differences=[]
    if stage is None:
        by_id={r["id"]:r for r in errors}
        for sample in ds:
            if sample["image_id"] not in by_id: continue
            f=model.backbone(sample["image"][None].to(device))[-2]
            v,r=regions(sample,*f.shape[-2:],device)
            ctl=matched_background(r,v)
            if ctl is None: continue
            avg=pool(f[0],v)[:,None,None]
            tests=torch.cat((f,f+(avg-f)*r,f+(avg-f)*ctl))
            zs=head(model.backbone.stages[3](tests),[sample["geometry"]]*3)[:,15].tolist()
            delta=float(zs[2]-zs[1])
            row=by_id[sample["image_id"]]
            row.update(c4_roi_drop=zs[0]-zs[1],c4_background_drop=zs[0]-zs[2],c4_difference=delta)
            differences.append(delta)
        if differences and np.median(differences)>0: stage="C4"
    summary={"stage":stage,"dev_n":len(rows),"fn":len(errors),"positive_inside_fn":count,
             "max_reconstruction_error":worst,"c4_matched_n":len(differences),
             "c4_median_difference":float(np.median(differences)) if differences else None,"errors":errors,"rows":rows}
    out.mkdir(exist_ok=True,parents=True)
    (out/"diagnosis.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return summary


@torch.inference_mode()
def training_stats(model,cfg,data,train_ids,stage,device):
    from data import VOCMultiTask,collate
    from torch.utils.data import DataLoader
    idx={"C4":2,"C5":3}[stage]
    block=model.backbone.stages[idx].blocks[-1]
    table={k:[] for k in ("pos","bg","neg","out_pos","out_bg","out_neg","pos_ids","neg_ids")}
    captured=[]
    hook=block.mlp.fc2.register_forward_pre_hook(lambda module,inputs: captured.append(inputs[0]))
    ds=VOCMultiTask(data,train_ids,train=False,canvas=cfg["canvas"],with_original=False)
    try:
        for ims,_,_,samples in DataLoader(ds,batch_size=8,collate_fn=collate):
            captured.clear()
            output=model.backbone(ims.to(device))[idx]
            hidden=captured[0]
            if hidden.shape[-1]==block.mlp.fc2.in_features:
                hidden=hidden.permute(0,3,1,2)
            assert hidden.shape[-2:]==output.shape[-2:]
            for j,s in enumerate(samples):
                v,r=regions(s,*output.shape[-2:],device)
                positive=int(s["class_labels"][15])==1
                if positive and (r.sum()==0 or (v-r).sum()<=0): continue
                for label,mask in ((("pos",r),("bg",v-r)) if positive else (("neg",v),)):
                    table[label].append(pool(hidden[j],mask).cpu().numpy())
                    table["out_"+label].append(pool(output[j],mask).cpu().numpy())
                table["pos_ids" if positive else "neg_ids"].append(s["image_id"])
    finally:
        hook.remove()
    return {k:np.asarray(v) for k,v in table.items()}
