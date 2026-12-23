"""Generate tables only after the six prediction archives pass independent checks."""
import env
import os,subprocess
from protocol import read,table,sha
from audit import compute,KEYS,LABELS,DIFFS,GROUPS,OUTPUTS,folder

def delta(data,a,b):
    return [x-y for x,y in zip(data[a],data[b])]
def line(values):
    return '| '+' | '.join(values)+' |'
def report(info,out):
    normal=out==env.BASE
    summary=env.HOME/'汇报数据/数据增强消融.csv' if normal else out/'数据增强消融.csv'
    rows=[];cirows=[]
    md=['# VOC_1214 数据增强消融实验','']
    n=info['percent']['native']
    f=info['percent']['full']
    md+=['固定知识蒸馏和训练预算，在相同的 315 张验证图上比较三组增强方案。以基础三头为主，完整模型用于观察加入区域精修和固定融合规则后的表现。','']
    for (a,b),name in zip(DIFFS,['加入基础增强','继续加入多尺度训练和 Mosaic','从无随机增强改为完整增强']):
        d=delta(n,a,b);e=delta(f,a,b)
        k=max(range(4),key=lambda i:abs(d[i]))
        md.append(f'- **{name}（{a} − {b}）**，基础三头均值变化 {d[-1]:+.4f} 个百分点，完整模型变化 {e[-1]:+.4f} 个百分点。基础三头中变化幅度最大的是 {LABELS[k]}（{d[k]:+.4f} 个百分点）。')
    ci=info['interval_fraction']
    def best(data,i):return max(GROUPS,key=lambda g:data[g][i])
    def bounds(key):
        l,h=ci[key]['CB']['mIoU']
        return f'[{l*100:+.2f}, {h*100:+.2f}]'
    d=delta(f,'C','B')
    md+=['','### 课堂汇报结论','',
        f'在这 315 张图上，{best(n,4)} 组的基础三头均值最高，{best(f,4)} 组的完整模型均值最高。对完整模型而言，加入基础增强使均值变化 {delta(f,"B","A")[4]:+.2f} 个百分点。继续加入多尺度训练和 Mosaic 后，检测 mAP50 变化 {d[1]:+.2f} 个百分点，分割 mIoU 变化 {d[3]:+.2f} 个百分点，均值变化 {d[4]:+.2f} 个百分点。']
    if all(l<=0<=h for group in ci.values() for l,h in [v['mean'] for v in group.values()]):
        md[-1]+='全部均值差的配对区间均包含零，尚不能认定某一组在综合表现上稳定领先。'
    md+=['',f'相对 A 组，C 组的基础三头 mAP75 变化 {delta(n,"C","A")[2]:+.2f} 个百分点，完整模型变化 {delta(f,"C","A")[2]:+.2f} 个百分点。分割方面，C 组相对 B 组的基础三头 mIoU 变化 {delta(n,"C","B")[3]:+.2f} 个百分点，95% 配对区间为 {bounds("native")}。加入精修和融合后，差值为 {d[3]:+.2f} 个百分点，区间为 {bounds("full")}。']
    md+=['','![三组验证成绩](三组成绩.png)','']
    for key,title in OUTPUTS.items():
        data=info['percent'][key]
        md+=['## '+title,'',line(['组别或对照','单位',*LABELS]),line(['---','---']+['---:']*5)]
        for label,unit,values in ([(g+' '+name,'%',data[g]) for g,name in GROUPS.items()]+
                                  [(a+' − '+b,'百分点',delta(data,a,b)) for a,b in DIFFS]):
            values=[format(v,'.4f' if unit=='%' else '+.4f') for v in values]
            md.append(line([label,unit,*values]))
            rows.append({'验证图像数':315,'输出':title,'组别或对照':label,'单位':unit,**dict(zip(LABELS,values))})
        md+=['','三项均值差的 95% 配对区间（百分点）','']
        for a,b in DIFFS:
            for k,label,d in zip(KEYS,LABELS,delta(data,a,b)):
                l,h=[v*100 for v in info['interval_fraction'][key][a+b][k]]
                cirows.append({'输出':title,'对比':a+' − '+b,'指标':label,'差值（百分点）':f'{d:+.4f}',
                               '下限':f'{l:+.4f}','上限':f'{h:+.4f}','重采样次数':2000})
                if k=='mean':
                    note='区间包含零，变化方向仍有不确定性' if l<=0<=h else ('区间均高于零' if l>0 else '区间均低于零')
                    md.append(f'- {a} − {b} 为 [{l:+.4f}, {h:+.4f}]，{note}。')
        md.append('')
    table(summary,rows);table(out/'配对区间.csv',cirows)
    md+=['![三任务变化与区间](指标变化.png)','',
         '均值为 Macro-F1、mAP50、mIoU 的算术平均，mAP75 单独反映严格定位能力。分类忽略困难标签，检测按原图整数坐标计算全点插值 AP，分割计入背景并忽略 255。各项差值均在舍入前计算。','',
         '每次从 315 张图中有放回地抽取 315 张，各组共享抽样编号。以 20261214 为种子重复 2,000 次，取差值的第 2.5、97.5 百分位。区间反映验证图抽样波动，单次训练无法估计不同训练种子的波动。','',
         'C − B 同时改变多尺度训练和 Mosaic，无法分别确定两者的贡献。完整模型统一使用 C 配方在训练集内部确定的排序器和阈值，可能更适配 C。验证分数不代表独立测试成绩。','',
         '## 训练过程','',line(['组别','主阶段耗时（分钟）','精修耗时（分钟）','主阶段显存峰值（GiB）','激活重计算']),line(['---','---:','---:','---:','---'])]
    for g in GROUPS:
        root=folder(g)
        c=read(root/'complete.json');r=read(root/'regions/complete.json')
        md.append(line([g,f"{c['seconds']/60:.1f}",f"{r['seconds']/60:.1f}",f"{c['peak_GiB']:.2f}",'开启' if read(root/'memory.json')['checkpoint'] else '关闭']))
    md+=['','![训练曲线](训练损失.png)','',
         '显存不足时沿用原代码的反向重计算策略，批量及梯度累积不变。不同时间段的 GPU 负载不同，耗时仅作运行记录。','',
         '## 实验设置与复核','']
    design=(env.BASE/'实验设计.md').read_text('utf8')
    md.append(design.split('\n',2)[-1].replace('## ','### ') if normal else '[实验设计](../实验设计.md)')
    prefix='runs/' if normal else ''
    md+=['',f'[汇总及权重摘要]({prefix}summary.json) · [逐项配对区间](配对区间.csv) · [核验清单](校验清单.csv)','']
    for g in GROUPS:
        md.append(f'- {g} 组　[基础三头]({prefix}{g}/validation/native/predictions.zip)　[完整输出]({prefix}{g}/validation/predictions.zip)　[独立评分]({prefix}{g}/validation/independent_check.json)')
    (out/'实验说明.md').write_text('\n'.join(md)+'\n','utf8')
    paths=[summary,*out.glob('*.png'),*out.glob('*.md'),*env.BASE.glob('*.py'),out/'样例参数.json',out/'配对区间.csv']
    paths+=[p for p in env.WORK.rglob('*') if p.is_file() and p.suffix in ('.csv','.zip','.json','.pt','.pth','.npz') and p.name not in ('status.json','resume.pt','校验清单.csv')]
    table(out/'校验清单.csv',[{'相对最新模型目录':p.relative_to(env.HOME).as_posix(),'字节':p.stat().st_size,'SHA256':sha(p)} for p in sorted(set(paths))])
    print(summary,flush=True)

if __name__=='__main__':
    out=env.BASE if env.WORK==env.BASE/'runs' else env.WORK
    info=compute()
    from examples import export
    export(out)
    subprocess.run([os.environ.get('AUG_PLOT_PYTHON','D:/anaconda3/python.exe'),'-B',str(env.BASE/'figures.py')],check=True)
    report(info,out)
