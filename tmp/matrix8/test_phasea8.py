import os,sys,json,tempfile
from pathlib import Path
course=Path('大作业'); repo=Path.cwd();s=repo/'tmp/matrix8';sys.path.insert(0,str(s));sys.path.insert(0,str(repo/'tmp/clean_plant3_local_replay/vendor'));sys.path.append(str(repo/'tmp/clean_plant3'))
os.environ.update(VOC_TRAIN_CODE=str(course/'基线（不包括权重）/_train'),VOC_RUN_DATA=str(course/'VOCdataset'),PHASE8_STUDY=str(repo/'tmp/overall5'), PHASE8_A=str(repo/'tmp/general7'),PHASE8_B=str(repo/'tmp/general7b'))
import phasea8 as p
sys.path.insert(0,str(p.STUDY));import overall5 as ev
import torch
with torch.inference_mode():
 ed={k:p.get_editor(k) for k in ('a','b')};payload=torch.load(repo/'tmp/epoch21_cloud_review/best_epoch21_model.pth',map_location='cpu',weights_only=True);cfg=payload['args'];m=ev.MultiTaskModel(ev.build_backbone(None,pretrained=False),ev.MultiTaskHeads());m.load_state_dict(payload['model']);m.float().cuda().eval().requires_grad_(False);del payload
 train,order=ev.split_ids(ev.DATA,cfg['seed'],cfg['train_ratio']);patches={'identity':{}}
 for st,x in ed.items():
  b,d=x.fit(m,p.make_loader(ev,train[:8],cfg),'cuda');
  for n in x.GRID[1:]:patches[st+'_'+n]=x.make_delta(m,b,n)
  if st=='a':
   for n,(src,keys) in p.SINGLES.items():patches['a_single_'+n]={k:patches['a_'+src][k] for k in keys}
 with tempfile.TemporaryDirectory() as td:
  p.OUT=Path(td);(p.OUT/'records').mkdir();p.run_split(ev,m,cfg,order[:2],{'cls':['identity','box_and_mask'],'det':['identity','box_mask'],'seg':['identity','image_and_box']},patches,'smoke');base=p.read_rows('identity','smoke');rr=[p.merge(r,x) for r,x in zip(base,p.read_rows('b_background_minus100','smoke'))];print('OK',len(patches),len(rr),ev.scores(rr,ev.IDENTITY)['mean'])
