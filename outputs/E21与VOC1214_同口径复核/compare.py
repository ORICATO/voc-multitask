"""复核固定验证集上的 E21 和 VOC_1214。仅推理，无选模、调参或重训。"""
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT / "outputs" / "E21_三组迁移实验"
NEW = ROOT / "最新模型_VOC_1214" / "模型与对照" / "VOC_1214"
E21 = ROOT / "tmp" / "epoch21_cloud_review" / "best_epoch21_model.pth"
os.environ["VOC_DATA"] = str(NEW.parents[1] / "复现数据" / "VOCdataset")
sys.path[:0] = list(map(str, (NEW / "src", NEW / "local/lib", OLD / "源码")))

import numpy as np
from numpy._core.multiarray import scalar
from PIL import Image
import torch
import torch.backends.cudnn as cudnn
from protocol import NAMES, outer, targets, load, sha, read, idsha, table, save
from predict import Predictor, DEFAULT
from infer import native, finish, inputs, quantize
from metrics import confusion, f1, det_result, report, ious
from uncertainty import distribution, interval
from voc_kd_inputs.data import MEAN, STD
from voc_kd_inputs.backbone import build_backbone
from voc_kd_inputs.model import MultiTaskModel
from voc_kd_inputs.voc_heads import MultiTaskHeads, ImageGeometry
from voc_kd_inputs.overall_rules import prepare, apply_cls, apply_seg


def sample_e21(im, side):
    # Same RGB resizing and zero padding as E21 inference.preprocess.
    geo = ImageGeometry.letterbox(im.shape[:2], (side, side))
    h, w = geo.resized_size
    left, top = geo.pad_xy
    canvas = np.zeros((side, side, 3), dtype=np.float32)
    view = Image.fromarray(im).resize((w,h), Image.Resampling.BILINEAR)
    canvas[top:top+h,left:left+w] = np.asarray(view, dtype=np.float32)/255.
    return torch.from_numpy(((canvas-MEAN)/STD).transpose(2,0,1).copy()), geo


def get_e21():
    assert sha(E21) == '0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f'
    with torch.serialization.safe_globals([(scalar,"numpy.core.multiarray.scalar"), np.dtype,
            np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]):
        ck = torch.load(E21, map_location='cpu', weights_only=True)
    assert ck['epoch'] == 20 and ck['args']['canvas'] == 512
    net = MultiTaskModel(build_backbone(None,pretrained=False),MultiTaskHeads())
    net.load_state_dict(ck['model'],strict=True)
    return net.eval().cuda().requires_grad_(False)


def pack(tag, records):
    labels, det, cm = zip(*records)
    return tag, (np.stack(labels), list(det), np.stack(cm))


def infer_e21(net, samples, side):
    plain, joint = [], []
    for start in range(0, len(samples), 4):
        batch = samples[start:start+4]
        x, geo = zip(*(sample_e21(a[0],side) for a in batch))
        out = net(torch.stack(x).cuda(),geo)
        preds = net.heads.predict(out,geo,class_threshold=.5,score_threshold=.05,nms_iou=.60)
        for item,logit,g,(_,mask,_,_) in zip(preds,out['segmentation'],geo,batch,strict=True):
            ctx = prepare(item,logit,g)
            # J branch from E21 abc_model.base_compare, just the original inference rules.
            sc = item['scores']*(.5+.5*(4*ctx.support).clamp(max=1).sqrt())
            for rows, present, score, pred in [
                (plain,item['class_present'],item['scores'],item['mask']),
                (joint,apply_cls(ctx,'box_and_mask'),sc,apply_seg(ctx,'image_and_box'))]:
                a = np.column_stack((item['boxes'].cpu().numpy(),item['labels'].cpu().numpy()-1,score.cpu().numpy()))
                a = a[np.argsort(-a[:,5],kind='stable')]
                rows.append((present.cpu().numpy(),quantize(a,mask.shape),confusion(pred.cpu().numpy(),mask)))
    return dict([pack('E21_native_'+str(side),plain),pack('E21_J_'+str(side),joint)])


def infer_new(model, samples, side, y):
    plain, global_only, local_only = [], [], []
    for im,m,_,_ in samples:
        x,v,g = inputs([im],side,model.device)
        r = native(model.model.core(x,v),0,g[0])
        p = finish(r,'native')
        plain.append((p['present'],p['det'],confusion(p['mask'],m)))
        global_only.append(r['g'].cpu().numpy()>=.5)
        local_only.append(r['l'].cpu().numpy()>=.5)
    tag,data = pack('VOC1214_native_'+str(side),plain)
    sub = [100*f1(np.stack(t),y).mean() for t in [global_only,local_only,data[0]]]
    print(tag,'F1 global/local/both',sub,flush=True)
    return tag,data,sub


def archive(name,ids,samples):
    with np.load(OLD/'评估'/(name+'.npz'),allow_pickle=False) as z:
        assert z['ids'].tolist() == ids
        a = np.column_stack((z['boxes'],z['labels']-1,z['scores']))
        det = []
        for t,(_,mask,_,_) in zip(np.split(a,z['counts'].cumsum()[:-1]),samples,strict=True):
            det.append(quantize(t[np.argsort(-t[:,5],kind='stable')],mask.shape))
        return z['classification'],det,z['cm']


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    tr,ids = outer()
    for s,code in [('train',tr),('validation',ids)]:
        assert (OLD/(s+'_ids.txt')).read_text('utf-8-sig').split() == code
    assert sha(DEFAULT) == read(NEW/'validation'/'verified.json')['weight']
    meta = dict(train=idsha(tr),validation=idsha(ids),n=len(ids),E21=sha(E21),VOC1214=sha(DEFAULT),
                torch=str(torch.__version__),device=torch.cuda.get_device_name(0),cls_f1={},check={})
    samples = [load(i) for i in ids]
    y = targets(ids)
    gt = [(b,c) for _,_,b,c in samples]
    results, byclass, summaries = {}, [], []
    def add(key,data):
        p,d,m = data
        row = report(y,p,gt,d,m)
        print(key,{k:round(v*100,5) for k,v in row.items() if k!='N'},flush=True)
        s = dict(model=key,**{k:round(float(v*100),6) for k,v in row.items() if k!='N'})
        ap50,hits,_ ,_ = det_result(d,gt,.5)
        ap75,high,_,_ = det_result(d,gt,.75)
        show = np.concatenate(d)[:,5]>=.5
        s.update(hit50_all=int(hits.sum()),hit75_all=int(high.sum()),n_boxes=len(hits),
                 tp_at_score05=int((hits&show).sum()),fp_at_score05=int((~hits&show).sum()))
        summaries.append(s)
        scores = np.stack([f1(p,y),ap50,ap75,ious(m.sum(0))[1:]],axis=-1)
        for cl,vals in zip(NAMES,scores,strict=True):
            byclass.append(dict(model=key,category=cl,**dict(zip(['F1','AP50','AP75','IoU'],(100*vals).round(6)))))
        results[key]=data
        return row
    for branch in ('J','C'):
        add('E21_'+branch+'_archive_512', archive(branch,ids,samples))
    print('Running fixed weights...',flush=True)
    cudnn.benchmark=False
    tf32,deterministic = cudnn.allow_tf32,cudnn.deterministic
    cudnn.allow_tf32=False
    cudnn.deterministic=True
    old=get_e21()
    for side in (512,576):
        for k,v in infer_e21(old,samples,side).items():
            add(k,v)
    del old
    cudnn.allow_tf32=tf32
    cudnn.deterministic=deterministic
    new=Predictor()
    for side in (512,576):
        k,v,a=infer_new(new,samples,side,y)
        r=add(k,v)
        meta['cls_f1'][str(side)]=dict(zip(['global','local','both'],a))
        if side==576:
            ref=read(NEW/'validation/native/scores.json')
            meta['check']['new_abs_max']=max(abs(r[x]-ref[x]) for x in r)
    del new
    replay=results['E21_J_512']
    archived=results['E21_J_archive_512']
    meta['check']['J_cls_mismatch']=int((replay[0]!=archived[0]).sum())
    meta['check']['J_confusion_mismatch']=int((replay[2]!=archived[2]).sum())
    meta['check']['J_det_mismatch_images']=sum(not np.array_equal(a,b) for a,b in zip(replay[1],archived[1]))
    table(OUT/'scores.csv',summaries)
    table(OUT/'class_scores.csv',byclass)
    print(meta['check'],flush=True)
    def boot(k):
        p,d,m=results[k]
        return distribution(y,p,gt,d,m)
    v=boot('VOC1214_native_576')
    for k in ('E21_J_512','VOC1214_native_512'):
        val=interval((v-boot(k))*100)
        print('paired delta (pp)',k, val,flush=True)
        meta['VOC1214_native_576_minus_'+k+'_pp']=val
    save(OUT/'checks.json',meta)


if __name__=='__main__':
    main()
