"""One matched FP32 epoch with gradients through C3 and both downstream feature paths."""
from pathlib import Path
import time

import torch
from torch.utils.checkpoint import checkpoint_sequential


C3="backbone.stages.1.blocks.2."
DET="heads.detection."


def groups(model):
    head={k:p for k,p in model.named_parameters() if k.startswith(DET) and k!=DET+"scales"}
    block={k:p for k,p in model.named_parameters() if k.startswith(C3)}
    if not head or len(block)!=10 or sum(p.numel() for p in block.values())!=540928:
        raise ValueError("Unexpected FCOS or ConvNeXt V2-B C3 block")
    return head,block


def features(model,images,checkpoint_blocks):
    if not checkpoint_blocks:
        # All prefix weights and inputs are frozen. Autograd starts at the selected C3 block.
        return model.backbone(images)
    trunk=model.backbone
    c2=trunk.stages[0](trunk.stem(images))
    c3=trunk.stages[1](c2)
    result=[c2,c3]
    for stage in trunk.stages[2:]:
        x=stage.downsample(result[-1])
        result.append(checkpoint_sequential(stage.blocks,max(1,len(stage.blocks)//3),x,use_reentrant=False))
    return result


def restore(model,saved):
    model.heads.detection.load_state_dict(saved["detection"],strict=True)
    model.backbone.stages[1].blocks[2].load_state_dict(saved["c3"],strict=True)


def delta_check(model,source,allowed,old):
    changed=old.changes(model,source,allowed)
    old.check(any(k.startswith(C3) for k in changed) and any(k.startswith(DET) for k in changed),
              "Expected changes in both C3 and the FCOS head")
    return changed


def one_epoch(model,ds,ids,arm,masked,folder,protocol,epoch,plan_digest,deadline,student,old,
              *,profile_steps=None):
    """Caller installs pristine A0 before each call. Successful epochs alone replace resume.pth."""
    head,block=groups(model)
    det=model.heads.detection
    c3=model.backbone.stages[1].blocks[2]
    device=next(det.parameters()).device
    batch=protocol["physical_batch"]
    effective=protocol["effective_batch"]
    path=Path(folder)/arm/"resume.pth"
    history=[]
    plan=student.epoch_plan(ids,42,epoch)
    old.check(list(ds.ids)==ids and not ds.train and ds.with_original and ds.canvas==512,"Wrong training dataset")
    old.check(arm in ("A1","A2") and ((arm=="A2")== (masked is not None)),"Wrong teacher/arm pairing")
    old.check(not torch.is_inference_mode_enabled(),"Training requires gradients")
    start=time.perf_counter()
    before={"c3":student._cpu_state(c3),"detection":student._cpu_state(det)}
    model.eval().requires_grad_(False)
    det.train()
    for p in (*head.values(),*block.values()):
        p.requires_grad_(True)
    old.check({k for k,p in model.named_parameters() if p.requires_grad}==head.keys()|block.keys(),
              "Unexpected trainable parameters")
    opt=torch.optim.AdamW([{"params":list(head.values()),"lr":protocol["lr_head"]},
                           {"params":list(block.values()),"lr":protocol["lr_c3"]}],weight_decay=.01)
    committed=False
    try:
        if profile_steps is None and epoch>1:
            s=old_checkpoint(path)
            old.check(s["protocol"]==protocol and s["epoch"]==epoch-1 and len(s["history"])==epoch-1,
                      "Invalid preceding complete epoch or optimizer protocol")
            restore(model,s)
            opt.load_state_dict(s["optimizer"])
            history=s["history"]
            del s
        elif profile_steps is None:
            old.check(not path.exists(),"Refusing to overwrite an existing first epoch")
        sums,counts={},{}
        seen=steps=0
        grad_norms={}
        with torch.enable_grad(),torch.autocast(device_type=device.type,enabled=False):
            for pos in range(0,len(ids),effective):
                window=plan[pos:pos+effective]
                opt.zero_grad(set_to_none=True)
                for off in range(0,len(window),batch):
                    old.time_left(deadline)
                    chunk=window[off:off+batch]
                    samples=[]
                    for j,flip in chunk:
                        s=ds[j]
                        old.check(s["image_id"]==ids[j],"Unexpected image order")
                        samples.append(student._view(s,flip))
                    images=torch.stack([s["image"] for s in samples]).to(device=device,dtype=torch.float32)
                    pyramid=features(model,images,protocol["checkpoint_downstream"])
                    old.check(not pyramid[0].requires_grad and all(x.requires_grad for x in pyramid[1:]),
                              "Lost a C3 gradient path through C4/C5")
                    ys=det(pyramid)
                    losses=det.losses(ys,[{"boxes":s["boxes"],"labels":s["labels"]} for s in samples],
                                      [s["geometry"] for s in samples])
                    objective=sum(losses.values())
                    if arm=="A2":
                        cls,box,ev=student.selective_distillation_losses(det,ys,samples,masked)
                        objective=objective+.25*cls+.25*box
                        losses.update(kd_cls=cls,kd_box=box)
                        for k,n in ev.items():
                            counts[k]=counts.get(k,0)+n
                    if not torch.isfinite(objective).item():
                        raise FloatingPointError("Nonfinite student objective")
                    (objective*(len(samples)/len(window))).backward()
                    for k,v in losses.items():
                        sums[k]=sums.get(k,0.)+len(samples)*float(v.detach())
                    seen+=len(samples)
                    # Do not keep a preceding microbatch's activations alive during the next forward.
                    del ys,pyramid,losses,objective,images
                if steps==0:
                    for name,params in (("head",head),("c3",block)):
                        norm=torch.stack([p.grad.detach().norm() for p in params.values() if p.grad is not None]).norm()
                        old.check(torch.isfinite(norm).item() and norm.item()>0,f"Missing or nonfinite {name} gradient")
                        grad_norms[name]=float(norm)
                opt.step()
                steps+=1
                if profile_steps is not None and steps==profile_steps:
                    break
        student._sync(device)
        old.time_left(deadline)
        elapsed=time.perf_counter()-start
        stats=dict(epoch=epoch,images=seen,optimizer_steps=steps,plan_sha256=plan_digest,
                   elapsed_s=elapsed,losses={k:v/seen for k,v in sums.items()},counts=counts,
                   first_step_grad_norm=grad_norms)
        if profile_steps is not None:
            old.check(steps==profile_steps,"Incomplete requested profile")
            return {**stats,"status":"profiled","seconds_per_step":elapsed/steps,"protocol":protocol}
        old.check(seen==len(ids) and steps==(len(ids)+effective-1)//effective,"Incomplete epoch")
        old.check(torch.equal(det.scales.detach().cpu(),before["detection"]["scales"]),"Frozen scales changed")
        for name,params in (("head",head),("C3",block)):
            old.check(all(bool(torch.isfinite(p.detach()).all()) for p in params.values()),f"Nonfinite {name} weights")
        history.append(stats)
        student._save(dict(epoch=epoch,c3=student._cpu_state(c3),detection=student._cpu_state(det),
                           optimizer=opt.state_dict(),history=history,protocol=protocol),path)
        committed=True
        return stats
    finally:
        if not committed:
            restore(model,before)
        model.zero_grad(set_to_none=True)
        model.eval().requires_grad_(False)


def old_checkpoint(path):
    return torch.load(path,map_location="cpu",weights_only=True)
