"""Paired teacher-free / detection-distillation training of the fixed VOC student."""
import hashlib
import inspect
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from voc_heads.assignment import assign_points, make_points, valid_points


def epoch_plan(ids, seed, epoch):
    indices = list(range(len(ids)))
    random.Random(f"voc-student-shuffle/{seed}/{epoch}").shuffle(indices)
    return [(i, bool(hashlib.sha256(f"voc-student-flip/{seed}/{epoch}/{ids[i]}".encode()).digest()[0] & 1))
            for i in indices]


def _view(sample, flip):
    geo = sample["geometry"]
    if geo.flipped:
        raise ValueError("Student dataset must yield unflipped originals")
    if not flip:
        return sample
    left, top = geo.pad_xy
    h, w = geo.resized_size
    image = sample["image"].clone()
    content = image[:, top:top+h, left:left+w]
    content.copy_(content.flip(-1))
    boxes = sample["boxes"].clone()
    boxes[:, [0,2]] = (2*left+w)-boxes[:, [2,0]]
    return {**sample, "image":image,"boxes":boxes,"geometry":replace(geo, flipped=True)}


def _iou_giou(a, b):
    inter = (torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    union = (a[...,2:]-a[...,:2]).clamp_min(0).prod(-1)+(b[...,2:]-b[...,:2]).clamp_min(0).prod(-1)-inter
    enclosing = (torch.maximum(a[...,2:],b[...,2:])-torch.minimum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
    iou = inter / union.clamp_min(1.e-7)
    return iou, iou - (enclosing-union)/enclosing.clamp_min(1.e-7)


def distillation_losses(head, outputs, batch, cache):
    """Pool points within each XML object, then weight tiny or crowded objects twice."""
    return _distillation(head, outputs, batch, cache, selective=False)


def selective_distillation_losses(head, outputs, batch, cache):
    """Use independently selected view/GT tasks and current per-point advantages."""
    return _distillation(head, outputs, batch, cache, selective=True)


selective_distillation_losses.protocol = {
    "version": 1,
    "static_selection": "starting_student_per_xml_gt_per_view_separate_cls_and_box_flags",
    "classification": "teacher_raw_true_class_sigmoid_strictly_greater_at_current_native_positive",
    "classification_target": "all_20_sigmoid_logits_BCE_at_T2_times_T_squared",
    "localization": "teacher_IoU_to_GT_strictly_greater_at_current_native_positive_then_1_minus_GIoU",
    "reduction": "mean_over_passing_points_of_each_GT_then_equal_mean_of_active_GTs_per_task_in_effective_batch",
    "target_weight_tiny_or_crowded": 1,
}


def _distillation(head, outputs, batch, cache, *, selective):
    logits = torch.cat([o.class_logits.flatten(2).transpose(1,2).float() for o in outputs],dim=1)
    dists = torch.cat([o.distances.flatten(2).transpose(1,2).float() for o in outputs],dim=1)
    points, strides = make_points([o.class_logits.shape[-2:] for o in outputs], logits.device)
    cls_loss, box_loss = logits.new_zeros(()), logits.new_zeros(())
    cls_w, box_w = 0, 0
    counts = dict(eligible_gt=0,kd_cls_gt=0,kd_box_gt=0,kd_cls_points=0,kd_box_points=0)
    if selective:
        counts.update(mask_cls_gt=0, mask_box_gt=0, mask_cls_points=0, mask_box_points=0)
    for i, s in enumerate(batch):
        iid,geo = s["image_id"],s["geometry"]
        row = cache[iid]
        gt=s["original_boxes"].float()
        if row["id"]!=iid or list(geo.original_size)!=row["size"] or len(row["gt"]["labels"])!=len(gt):
            raise ValueError(f"Incorrect teacher evidence for {iid}")
        if not len(gt):
            continue
        if not torch.allclose(gt.cpu(),torch.tensor(row["gt"]["boxes"],dtype=torch.float32),atol=.05,rtol=0) or s["labels"].tolist()!=row["gt"]["labels"]:
            raise ValueError(f"Teacher and student GT IDs or coordinates differ on {iid}")
        maskview = "flip" if geo.flipped else "original"
        v = row["views"][maskview]
        if selective:
            eligible = [r for r in row["instances"] if r["distill_cls"][maskview] or r["distill_box"][maskview]]
        else:
            eligible = [r for r in row["instances"] if r["eligible"] and r["matches"][maskview] is not None]
        counts["eligible_gt"]+=len(eligible)
        if not eligible:
            continue
        if not selective:
            areas = (gt[:,2:]-gt[:,:2]).prod(1)
            intersect=(torch.minimum(gt[:,None,2:],gt[None,:,2:])-torch.maximum(gt[:,None,:2],gt[None,:,:2])).clamp_min(0).prod(-1)
            intersect.fill_diagonal_(0)
            crowded=intersect.amax(1)>=.5*areas
        matched,_=assign_points(points,strides,valid_points(points,geo),s["boxes"].to(points),s["labels"].to(points.device),boundaries=head.boundaries)
        for r in eligible:
            k=r["gt_index"]
            j=r["matches"][maskview]
            if j is None or v["labels"][j]!=r["label"] or r["label"]!=int(s["labels"][k]):
                raise ValueError(f"Invalid eligible teacher match: {iid}/{k}")
            keep=matched==k
            n=int(keep.sum())
            if selective and n != r["points_by_view"][maskview]:
                raise ValueError(f"Native positive count differs from selective cache: {iid}/{k}/{maskview}")
            if not n:
                continue
            w=1 if selective else (2 if r["tiny"] or bool(crowded[k]) else 1)
            if not selective or r["distill_cls"][maskview]:
                tlog=logits.new_tensor(v["logits"][j])
                if tlog.shape!=(20,) or not bool(torch.isfinite(tlog).all()):
                    raise ValueError(f"Invalid 20-class teacher logits: {iid}/{k}")
                student_logits=logits[i,keep]
                if selective:
                    c=r["label"]-1
                    if not 0 <= c < 20:
                        raise ValueError(f"Invalid VOC foreground label: {iid}/{k}")
                    counts["mask_cls_gt"]+=1
                    counts["mask_cls_points"]+=n
                    stronger=tlog[c].sigmoid() > student_logits[:,c].detach().sigmoid()
                    student_logits=student_logits[stronger]
                ncls=len(student_logits)
                if ncls:
                    target=(tlog/2).sigmoid().expand(ncls,-1)
                    cls_loss += w*4*F.binary_cross_entropy_with_logits(student_logits/2,target)
                    cls_w+=w
                    counts["kd_cls_gt"]+=1
                    counts["kd_cls_points"]+=ncls
            if selective:
                if not r["distill_box"][maskview]:
                    continue
                counts["mask_box_gt"]+=1
                counts["mask_box_points"]+=n
            xy=points[keep]
            off=dists[i,keep]
            student=geo.boxes_to_original(torch.cat((xy-off[:,:2],xy+off[:,2:]),dim=-1))
            teacher=student.new_tensor(v["boxes"][j])
            reference=gt[k].to(student)
            better=_iou_giou(teacher,reference)[0]>_iou_giou(student.detach(),reference)[0]
            nbox=int(better.sum())
            if nbox:
                box_loss+=w*(1-_iou_giou(student[better],teacher)[1]).mean()
                box_w+=w
                counts["kd_box_gt"]+=1
                counts["kd_box_points"]+=nbox
    return cls_loss/max(1,cls_w),box_loss/max(1,box_w),counts


def _batch_loss(model, batch, arm, cache, targeted_loss=None, checkpoint_head=False):
    det=model.heads.detection
    images=torch.stack([s["image"] for s in batch]).to(next(det.parameters()).device)
    with torch.no_grad():
        features=model.backbone(images)
    outs=checkpoint(det,features,use_reentrant=False) if checkpoint_head else det(features)
    native=det.losses(outs,[{"boxes":s["boxes"],"labels":s["labels"]} for s in batch],
                      [s["geometry"] for s in batch])
    logs={k:float(v.detach()) for k,v in native.items()}
    total=sum(native.values())
    cls=box=total.new_zeros(())
    if arm=="A2":
        loss_fn=distillation_losses if targeted_loss is None else targeted_loss
        cls,box,counts=loss_fn(det,outs,batch,cache)
        logs.update(kd_cls=float(cls.detach()),kd_box=float(box.detach()))
    else:
        counts={}
    return total,cls,box,logs,counts


def _effective_kd(chunks, name, index):
    """Microbatch losses already average active GTs. Recover their effective-batch mean."""
    weight=sum(counts[name] for _,_,_,counts in chunks)
    return sum(chunk[index]*chunk[3][name] for chunk in chunks)/max(1,weight)


def _save(payload,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target=Path(tmp)/path.name
        torch.save(payload,target)
        target.replace(path)


def _cpu_state(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def _due(deadline,deadline_unix):
    return ((deadline is not None and time.monotonic()>=deadline)
            or (deadline_unix is not None and time.time()>=deadline_unix))


def _sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def run_student(model, ds, train_ids, arm, cache, out_dir, *, epochs, batch_size=4,
                effective_batch=8, seed=42, source_sha256, cache_sha256=None,
                profile_steps=None, epoch_callback=None, deadline=None, deadline_unix=None,
                targeted_loss=None):
    """Train in place; a profile always rolls its optimizer updates back.

    The callback receives (one_based_epoch, trained_model, epoch_stats). It must
    overwrite outputs for that epoch idempotently if the process is interrupted.
    All persisted detection tensors + the source checkpoint reconstruct a full
    model. The returned model already contains the full trained state.
    A source-backed targeted_loss(head, outputs, batch, cache) may provide a
    versioned JSON protocol dict. A1 records this identity without evaluating KD.
    """
    arm=str(arm).upper()
    ids=list(train_ids)
    if arm not in ("A1","A2") or epochs<1 or batch_size<1 or effective_batch<batch_size:
        raise ValueError("Invalid arm, epoch count, or physical/effective batch")
    if not ids or len(ids)!=len(set(ids)) or not source_sha256 or ds.train or not ds.with_original:
        raise ValueError("Use unique training IDs, an unaugmented with_original dataset and a source hash")
    if torch.is_inference_mode_enabled():
        raise ValueError("run_student must be called outside torch.inference_mode()")
    if deadline is not None and deadline_unix is not None:
        raise ValueError("Set only one deadline")
    if profile_steps is not None and not 0<profile_steps<=epochs*math.ceil(len(ids)/effective_batch):
        raise ValueError("Profile steps must fit within the requested epochs")
    lookup={i:j for j,i in enumerate(ds.ids)}
    if not set(ids)<=lookup.keys():
        raise ValueError("Training IDs absent from supplied dataset")
    if arm=="A2":
        if cache is None or not set(ids)<=cache.keys():
            raise ValueError("A2 requires real teacher records for all supplied training IDs")
        if cache_sha256 is None or targeted_loss is not None:
            digest=hashlib.sha256()
            for iid in ids:
                digest.update(json.dumps(cache[iid],sort_keys=True,separators=(",",":"),allow_nan=False).encode())
            content_sha256=digest.hexdigest()
            if cache_sha256 is None:
                cache_sha256=content_sha256
    protocol=dict(format=1,arm=arm,source_sha256=source_sha256,cache_sha256=cache_sha256 if arm=="A2" else None,
                  ids_sha256=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest(),
                  seed=seed,physical_batch=batch_size,effective_batch=effective_batch,lr=.00005,
                  weight_decay=.01,temperature=2.,classification_kd_weight=.25,box_kd_weight=.25,
                  target_weight_tiny_or_crowded=2,assignment="all_native_assigned_positives_per_gt",
                  student_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if targeted_loss is not None:
        spec=getattr(targeted_loss,"protocol",None)
        if not inspect.isfunction(targeted_loss) or not isinstance(spec,dict) or not spec.get("version"):
            raise TypeError("targeted_loss requires a source-backed function with a versioned protocol dict")
        if targeted_loss.__closure__:
            raise ValueError("Put targeted loss configuration in its recorded protocol, outside a closure")
        source=inspect.getsourcefile(targeted_loss)
        if source is None or not Path(source).is_file():
            raise ValueError("targeted_loss source file is unavailable")
        protocol["targeted_loss"]={
            "function":targeted_loss.__qualname__,
            "function_sha256":hashlib.sha256(inspect.getsource(targeted_loss).encode()).hexdigest(),
            "source_sha256":hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "spec":json.loads(json.dumps(spec,sort_keys=True,allow_nan=False)),
        }
        protocol["target_weight_tiny_or_crowded"]=spec["target_weight_tiny_or_crowded"]
        if arm=="A2":
            protocol["cache_content_sha256"]=content_sha256
    resume=Path(out_dir)/arm/"resume.pth"
    det=model.heads.detection
    device=next(det.parameters()).device
    profiling=profile_steps is not None
    profile_initial=_cpu_state(det) if profiling else None
    original_flags=[(p,p.requires_grad) for p in model.parameters()]
    original_modes=[(mod,mod.training) for mod in model.modules()]
    initial_scales=det.scales.detach().cpu().clone()
    history=[]
    steps=images=done=0
    measured={}
    status="complete"
    _sync(device)
    started=time.perf_counter()
    try:
        model.eval().requires_grad_(False)
        det.train().requires_grad_(True)
        det.scales.requires_grad_(False)
        trainable=[p for p in det.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(trainable,lr=protocol["lr"],weight_decay=protocol["weight_decay"])
        if not profiling and resume.is_file():
            saved=torch.load(resume,map_location="cpu",weights_only=True)
            saved_protocol=saved["protocol"]
            # The original pilot used the same A1 and default A2 objectives.
            if targeted_loss is None and saved_protocol.get("student_code_sha256")=="bce4eb9cdd9de116ea8534721b6d1dfc04ea25e30f1527525dcf0fbb0153c52e":
                saved_protocol={**saved_protocol,"student_code_sha256":protocol["student_code_sha256"]}
            if saved_protocol!=protocol:
                raise ValueError("Student resume protocol differs from this run")
            done=int(saved["epoch"])
            history=saved["history"]
            if done!=len(history) or done>epochs:
                raise ValueError("Invalid or later-epoch student checkpoint")
            if not torch.equal(saved["detection"]["scales"],initial_scales):
                raise ValueError("Saved frozen FCOS scales differ from starting checkpoint")
            det.load_state_dict(saved["detection"],strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            del saved
        with torch.enable_grad():
            for epoch in range(done+1,epochs+1):
                if _due(deadline,deadline_unix):
                    status="deadline"
                    break
                epoch_start=time.perf_counter()
                before=_cpu_state(det) if deadline is not None or deadline_unix is not None else None
                plan=epoch_plan(ids,seed,epoch)
                plan_sha=hashlib.sha256(json.dumps([[ids[i],f] for i,f in plan],separators=(",",":")).encode()).hexdigest()
                totals,counts={},{}
                seen=updates=0
                det.train()
                for pos in range(0,len(ids),effective_batch):
                    window=plan[pos:pos+effective_batch]
                    optimizer.zero_grad(set_to_none=True)
                    targeted=arm=="A2" and targeted_loss is not None
                    pieces=[]
                    for offset in range(0,len(window),batch_size):
                        if _due(deadline,deadline_unix):
                            status="deadline"
                            break
                        chunk=window[offset:offset+batch_size]
                        samples=[]
                        for idx,flip in chunk:
                            s=ds[lookup[ids[idx]]]
                            if s["image_id"]!=ids[idx]:
                                raise ValueError("Student dataset changed image order")
                            samples.append(_view(s,flip))
                        # Save only frozen features and head outputs across microbatches.
                        # When accumulating active GTs, recompute head activations in backward.
                        defer=targeted and len(window)>batch_size
                        native,cls,box,values,events=_batch_loss(model,samples,arm,cache,targeted_loss,defer)
                        loss=native+.25*cls+.25*box
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError(f"Nonfinite {arm} training loss")
                        if targeted:
                            pieces.append((native*(len(samples)/len(window)),cls,box,events))
                            del values["kd_cls"],values["kd_box"]
                        else:
                            (loss*(len(samples)/len(window))).backward()
                        for k,v in values.items():
                            totals[k]=totals.get(k,0.)+len(samples)*v
                        for k,v in events.items():
                            counts[k]=counts.get(k,0)+v
                            measured[k]=measured.get(k,0)+v
                        seen+=len(samples)
                        images+=len(samples)
                    if status=="deadline":
                        optimizer.zero_grad(set_to_none=True)
                        pieces.clear()
                        break
                    if targeted:
                        cls=_effective_kd(pieces,"kd_cls_gt",1)
                        box=_effective_kd(pieces,"kd_box_gt",2)
                        (sum(piece[0] for piece in pieces)+.25*cls+.25*box).backward()
                        totals["kd_cls"]=totals.get("kd_cls",0.)+len(window)*float(cls.detach())
                        totals["kd_box"]=totals.get("kd_box",0.)+len(window)*float(box.detach())
                        pieces.clear()
                    optimizer.step()
                    steps+=1
                    updates+=1
                    if profiling and steps>=profile_steps:
                        status="profiled"
                        break
                _sync(device)
                if status=="deadline":
                    if before is not None:
                        det.load_state_dict(before,strict=True)
                    break
                if status=="profiled":
                    break
                if seen!=len(ids) or not torch.equal(initial_scales,det.scales.detach().cpu()):
                    raise ValueError("Incomplete training epoch or frozen scales changed")
                stats=dict(epoch=epoch,images=seen,optimizer_steps=updates,plan_sha256=plan_sha,
                           elapsed_s=time.perf_counter()-epoch_start,losses={k:v/seen for k,v in totals.items()},
                           counts=counts)
                history.append(stats)
                model.eval()
                if epoch_callback is not None and not profiling:
                    epoch_callback(epoch,model,stats)
                if not profiling:
                    _save(dict(epoch=epoch,detection=_cpu_state(det),optimizer=optimizer.state_dict(),
                               history=history,protocol=protocol),resume)
                done=epoch
        _sync(device)
        elapsed=time.perf_counter()-started
        result=dict(status=status,history=history,completed_epochs=done,images=images,
                    optimizer_steps=steps if profiling else sum(r["optimizer_steps"] for r in history),
                    invocation_optimizer_steps=steps,elapsed_s=elapsed,seconds_per_step=elapsed/steps if steps else None,
                    epochs_estimated_s=elapsed/steps*math.ceil(len(ids)/effective_batch) if steps else None,
                    measured_kd_counts=measured,protocol=protocol,
                    resume_path=str(resume) if not profiling and resume.exists() else None)
        if not profiling:
            result["model"]=model
        return result
    finally:
        if profiling:
            det.load_state_dict(profile_initial,strict=True)
            for p,flag in original_flags:
                p.requires_grad_(flag)
            for mod,mode in original_modes:
                mod.training=mode
        else:
            model.eval()
        model.zero_grad(set_to_none=True)
