from settings import plan
import torch

def restored(d,device,p):
    return torch.as_tensor(d["refined"],device=device)
