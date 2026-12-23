from pathlib import Path
import json,torch
import run10 as r
r.torch.manual_seed(42)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
base=torch.load(r.a.CHECKPOINT["original"],map_location="cpu",weights_only=True)
model=r.ev.MultiTaskModel(r.ev.build_backbone(None,pretrained=False),r.ev.MultiTaskHeads()).cuda().float().eval().requires_grad_(False)
model.load_state_dict(base["model"],strict=True)
cfg=base["args"]
s=json.loads(Path("output/summary.json").read_bytes()); lock=json.loads(Path("output/selection.json").read_bytes()); bank=torch.load("output/seg_patches.pt",map_location="cpu",weights_only=True)
ans={}
with torch.inference_mode():
 for name,ids in [("all",s["official_order"]),("hold",r.a.load_json(r.a.SPLIT_FILE)["hold"])]:
  loader=r.train_loader(ids,cfg); seg,seen=r.seg10.score(model,loader,bank,torch.device("cuda")); det,seen2=r.det10.collect(model,loader,cfg,(0,int(lock["det_diagnostic_percent"])),name); assert list(ids)==seen==seen2
  ans[name]={}
  for case,k in [("original","identity"),("seg_only",lock["seg_adopted"])]:
   x=seg[k]; assert abs(x["all"]["miou"]-s["scores"][case][name]["native"]["mIoU"])<1e-7
   ans[name][case]={g:{t:x[g][t] for t in ("small_class_macro_bg","small_fg_to_bg","small_fg_pixels","bg_to_fg","true_bg")} for g in ("all","without_pottedplant")}
  for case,k in [("original",0),("det_only",int(lock["det_diagnostic_percent"]))]:
   x=det[k]["all"];assert abs(x["mAP50"]-s["scores"][case][name]["native"]["mAP50"])<1e-7
   ans[name][case+"_boxes"]={g:x["sizes"][g] for g in ("tiny","small","medium","large")}
Path("locked_small_validation.json").write_text(json.dumps(ans,indent=2));print("SIZE_VALIDATION_DONE",flush=True)
