"""Verify historical and new controls and generate the fixed-candidate ablation supplement."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ablation6'))
from verify6 import COURSE, DATA, PREVIOUS, METRICS, RECIPES, SPLIT, equal, load, read_masks, require, score, sha, validate_decisions

STAGES={'a':COURSE/'跨类别权重编程实验/多头编辑对照', 'b':COURSE/'跨类别权重编程实验/分割头编辑'}
NAMES={'identity':'原始第 21 轮', 'a_bias_half':'多头偏置（半量）','a_bias_full':'多头偏置（全量）',
       'a_direction_half':'分类方向＋检测尺度（半量）','a_direction_full':'分类方向＋检测尺度（全量）',
       'a_combined_half':'多头偏置＋分类方向＋检测尺度（半量）','a_combined_full':'多头偏置＋分类方向＋检测尺度（全量）',
       'a_single_cls_bias':'仅分类头偏置（全量）','a_single_seg_bias':'仅分割头逐类偏置（全量，按训练像素 IoU）',
       'a_single_cls_direction':'仅分类权重方向及中心补偿（全量）','a_single_det_scales':'仅 FCOS 检测尺度（全量）',
       'b_background_minus020':'背景偏置 −0.20','b_background_minus040':'背景偏置 −0.40',
       'b_background_minus070':'背景偏置 −0.70','b_background_minus100':'背景偏置 −1.00',
       'b_foreground_exchange':'各前景类按混淆计数校准偏置','b_background_direction040':'背景卷积方向＋背景偏置 −0.40'}
MODES={'native':'原生','plant_assist':'仅盆栽检测辅助','joint':'联合'}
SPLITS={'dev':'开发集','hold':'留出集','all':'全部'}

def rows(out,n,s):
    with gzip.open(out/'records'/f'{n}_{s}.jsonl.gz','rt',encoding='utf-8') as stream:
        return [json.loads(l) for l in stream]

def merge_rows(ref,delta):
    merged=[]
    for r,p in zip(ref,delta,strict=True):
        require(r['id']==p['id'],'paired IDs')
        require(all(k in {'id','class_probabilities','boxes','box_classes','cls','det','seg'} for k in p),'GT constant')
        q=r.copy()
        for k,v in p.items():
            if isinstance(v,dict):
                require(v.keys()<=r[k].keys(),'valid subkeys')
                q[k]=dict(r[k],**v)
            else:q[k]=v
        merged.append(q)
    return merged

def main():
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path);parser.add_argument('target',type=Path);arg=parser.parse_args()
    arg.target.parent.mkdir(parents=True,exist_ok=True)
    fixed={'output/'+n for n in ('patches.pt','protocol.json','summary.json','fit_a.json','fit_b.json')}
    files={'launch.sh','phasea8.py','cloud.log'}|fixed|{f'output/records/{n}_{s}.jsonl.gz' for n in NAMES for s in ['dev','hold']}
    with tempfile.TemporaryDirectory(dir=arg.target.parent) as temp:
        stage=Path(temp)/'delivery';out=stage/'output'
        with zipfile.ZipFile(arg.archive) as z:
            require(set(z.namelist())==files and len(z.namelist())==len(files) and z.testzip() is None,'package contents and CRC');z.extractall(stage)
        proto,summ=load(out/'protocol.json'),load(out/'summary.json');require(sha(stage/'phasea8.py')==sha(HERE/'phasea8.py')==proto['source_sha'],'runner digest')
        require(list(NAMES)==proto['methods']==list(summ['scores']),'prespecified methods');require(proto['recipes']==RECIPES,'exact rules');require(proto['original_sha']== '0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f','original checkpoint');
        required_manifest={n[7:] for n in files if n.startswith('output/') and n!='output/summary.json'}
        require(summ['artifacts'].keys()==required_manifest,'complete manifest')
        for n,d in summ['artifacts'].items():require(sha(out/n)==d,'artifact checksum '+n)
        for k,d in STAGES.items():
            require(sha(d/'editor7.py')==proto['editor_sha'][k],'previous source '+k)
            for f,h in proto['reference'][k].items(): require(sha(d/'output'/f)==h,'previous '+f)
        declared=load(SPLIT); splits={s:proto[s+'_ids'] for s in ('dev','hold')};order=proto['official_order'];ids=sorted((DATA/'split_trainval.txt').read_text(encoding='utf-8-sig').split());random.Random(42).shuffle(ids)
        require(all(v==declared[s] for s,v in splits.items()) and set(order)==set(splits['dev']+splits['hold']) and len(set(order))==315 and ids[1258:]==order,'same split');require(ids[:1258]==proto['train_ids'],'train split')
        calibration={k:load(out/f'fit_{k}.json')==load(d/'output/fit_diagnostics.json') for k,d in STAGES.items()};require(all(calibration.values()),'training fit reproduction')
        log=(stage/'cloud.log').read_text(encoding='utf-8');require('PHASEA8_DONE 17 315' in log,'completed run');require(sum(l.startswith('ALL_VARIANTS_BATCH ') for l in log.splitlines())==40,'shared-forward batches')
        hist=read_masks(order); baseline={s:rows(out,'identity',s) for s in splits}; csvrows=[]
        reference={k:load(d/'output/selection.json')['development'] for k,d in STAGES.items()}; previous=load(STAGES['b']/'output/summary.json')['scores'];max_dev=0.
        for n in NAMES:
            partitions={}
            for s,bs in baseline.items():
                selected=bs if n=='identity' else merge_rows(bs,rows(out,n,s));require([r['id'] for r in selected]==splits[s],'ordered images')
                for r in selected:
                    r['_mask_hist']=hist[r['id']];validate_decisions(r)
                partitions[s]=selected
            index={r['id']:r for s in splits for r in partitions[s]};partitions['all']=[index[iid] for iid in order]
            for s,rr in partitions.items():
                for mode,recipe in RECIPES.items():
                    stats=score(rr,recipe);equal(stats,summ['scores'][n][s][mode],f'{n}/{s}/{mode}')
                    if mode=='joint' and s=='dev':
                        k,name= ('a','identity') if n=='identity' else n.split('_',1)
                        if name in reference[k]:
                            dif=max(abs(stats[m]-reference[k][name][m]) for m in METRICS);max_dev=max(max_dev,dif);require(dif<2e-6,f'historical dev {n}')
                    if n in ('identity','b_background_minus100') and mode!='plant_assist':
                        ref=previous['baseline' if n=='identity' else 'selected'][s][mode];require(max(abs(stats[m]-ref[m]) for m in METRICS)<2e-6,f'historic locked result {n}')
                    csvrows.append([n,NAMES[n],SPLITS[s],len(rr),MODES[mode],*[format(100*stats[m],'.8f') for m in METRICS],stats['plant']['small_tp'],stats['plant']['small_n'],stats['plant']['fp']])
        with (stage/'固定候选完整评分.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['候选ID','方法','划分','图像数','推理','分类Macro-F1','检测mAP50','分割mIoU','等权综合分','小盆栽命中','小盆栽总数','盆栽误报']);w.writerows(csvrows)
        summary=summ['scores']
        require(all(x==0 for x in load(out/'fit_a.json')['cls_shifts']), 'all training-fit classifier bias shifts zero')
        equal(summary['identity'], summary['a_single_cls_bias'], 'zero-bias exact control')
        equal(summary['a_bias_full'], summary['a_single_seg_bias'], 'physical bias groups coincident')
        doc=['# 已固定的单项编辑、多头组合和分割备选方法','',
            '在同一原始第 21 轮模型上比较 17 种参数设置。沿用此前预设的改动量，各方案的训练统计仅使用相同的 1,258 张训练图。补测将每组编辑写入任务头，在 157 张开发图和 158 张留出图上重新计算。共享骨干的特征按批计算一次；分类、检测、分割任务头对每组权重分别前向。下文使用百分制、三任务等权平均。', '',
            '多头偏置方案允许调整分类和分割偏置。实际训练校准给 20 个分类偏置的改动全为 0，故“仅分类头偏置”与原始模型完全相同，“仅分割头逐类偏置”与全量多头偏置在本实验中完全相同。方向组同时调整分类权重方向（含截距补偿）和检测头的五个尺度，组合组叠加这两组。半量和全量为同一个训练集参数改动的两种强度；四个单项对照都取全量。分割专项的固定背景偏置、逐类前景偏置和背景权重方向是同一位置的备选方案。','',
            '| 方法 | 原生全量综合 | 联合全量分类 | 联合全量检测 | 联合全量分割 | 联合全量综合 | 联合留出综合 |','|---|---:|---:|---:|---:|---:|---:|']
        for n,title in NAMES.items():
            a=summary[n]['all'];v=[a['native']['mean']]+[a['joint'][m] for m in METRICS]+[summary[n]['hold']['joint']['mean']];doc.append('| '+title+' | '+' | '.join(f'{100*z:.4f}' for z in v)+' |')
        doc+=['','开发集与留出集作为相同样本上的描述性对照，留出集结果不用于重新选择参数。此前两阶段按开发集选出的方案分别是原始权重和背景偏置 −1.00。每种权重的原生推理、仅盆栽检测辅助、三任务联合推理均已实测，共 153 行分划分评分。[完整评分 CSV](固定候选完整评分.csv) · [逐类评分](output/summary.json) · [复核记录](verification.json) · [固定实验协议](output/protocol.json)']
        (stage/'任务头候选消融.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
        audit={'methods':len(NAMES),'evaluation_splits':3,'inference_modes':3,'score_rows':len(csvrows),'image_masks_checked':len(hist),'train_fit_matches_historical':calibration,'max_previous_dev_error':max_dev,'source_archive_sha256':sha(arg.archive),'baseline_and_locked_winner_match':True}
        (stage/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(audit))
        if arg.target.exists():
            for f in stage.rglob('*'):
                if f.is_file():require(sha(arg.target/f.relative_to(stage))==sha(f),'existing output differs')
        else:stage.rename(arg.target)

if __name__=='__main__':main()
