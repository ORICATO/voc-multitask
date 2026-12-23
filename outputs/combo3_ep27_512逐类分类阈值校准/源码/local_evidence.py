import torch
import torch.nn.functional as F


@torch.inference_mode()
def local_evidence(head, c5, geo):
    channels, h, w = c5.shape
    left, top = geo.pad_xy
    rh, rw = geo.resized_size
    sides = geo.canvas_size
    y = (torch.arange(h,device=c5.device)+.5)*sides[0]/h
    x = (torch.arange(w,device=c5.device)+.5)*sides[1]/w
    valid = ((y[:,None] >= top)&(y[:,None]<top+rh)&(x[None,:]>=left)&(x[None,:]<left+rw))
    projection = head.classifier(c5.permute(1,2,0).float())
    values = projection[valid].T
    best = values.max(1).values
    n = values.shape[1]
    top = values.topk(min(n,8)).values
    out = {"peak":best,"best4":top[:,:4].mean(1),"best8":top.mean(1)}
    for window in (3,5):
        pooled = F.avg_pool2d((projection*valid[:,:,None]).permute(2,0,1),window,1,window//2)
        amount = F.avg_pool2d(valid[None].float(),window,1,window//2)
        best_grid = (pooled/amount.clamp_min(.65)).flatten(1).amax(1)
        out[f"window{window}"] = best_grid
    return {key:value.cpu().numpy() for key,value in out.items()}
