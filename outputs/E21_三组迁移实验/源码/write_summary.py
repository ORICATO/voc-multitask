"""Generate the numerical tables for the signed-off experiment from its persisted files."""
from pathlib import Path
from settings import ROOT,read,ZH,original_policy,digest
from report_data import OUT,table
def run():
    data=read(OUT/"scores.json")["scores"]
    check=read(OUT/"checks.json")
    assert check["lock"]==digest(ROOT/"方案锁定.json")
    selection=read(ROOT/"C.json")
    timing=read(OUT/"交付核验.json")
    ex=read(OUT/"验证集导出核验.json")
    pairs=table(OUT/"配对重采样.csv")
    doc=[]
    add=doc.append
    def pct(k,field="mean",s="validation"):
        return 100*data[k][s][field]
    def gain(a,b,k="mean",s="validation"):
        return pct(a,k,s)-pct(b,k,s)
    def interval(a,b,g):
        t=next(r for r in pairs if r["split"]==g and r["model"]==a and r["reference"]==b and r["metric"]=="mean")
        return f"{float(t['lo95']):+.3f} 至 {float(t['hi95']):+.3f}"
    add("# E21 联合推理迁移实验结果")
    add("将原始 E21 的 437 个基础权重张量固定。A 组只复用 E27C 的推理参数与逐类阈值。B 组在 A 的基础上复用 E27C-R 已训练的全部七个分支与小框排序器。C 组沿用结构，独立训练七个分支和排序器，并在开发集上重新校准规则。F 是使用重训权重与 E27 固定轮次和融合规则的辅助对照。")
    add("所有主表按百分制展示。综合分为分类 Macro-F1、检测 mAP50、分割 mIoU 的等权平均。mAP75 衡量严格定位，单列且不计入综合分。各项分差以未舍入的原始结果计算，单位为百分点。")
    add("## 主结果")
    titles=dict(J="J 原 E21 联合",A="A 只迁移规则",B="B 再迁移分支",C="C 全量分支重训",F="F 固定规则辅助对照",V_R="原 E27C-R 参照")
    s=["| 模型 | 开发 157 张 | 复核 158 张 | 验证 315 张 | 验证较 J | 复核较 J |","|---|---:|---:|---:|---:|---:|"]
    for k,title in titles.items():
        s.append(f"| {title} | {pct(k,s='development'):.3f} | {pct(k,s='review'):.3f} | {pct(k):.3f} | {gain(k,'J'):+.3f} | {gain(k,'J',s='review'):+.3f} |")
    add("\n".join(s))
    for group,title in (("validation","完整验证集"),("review","锁定后内部复核")):
        add("## "+title)
        s=["| 模型 | 分类 F1 | mAP50 | mAP75 | 分割 mIoU | 小目标命中 | 0.50 展示正确 / 误报 |","|---|---:|---:|---:|---:|---:|---:|"]
        for k,title in titles.items():
            r=data[k][group]
            s.append("| "+title+" | "+" | ".join(f"{r[x]*100:.3f}" for x in ("macro_f1","AP50","AP75","mIoU"))+f" | {r['sHit50']}/{r['small']} | {r['tp50']} / {r['fp50']} |")
        add("\n".join(s))
    add("## 分解各步变化")
    s=["| 对照 | 验证 F1 | 验证 mAP50 | 验证 mAP75 | 验证 mIoU | 验证综合 | 复核综合 | 复核 95% 区间 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,b,nm in [('A','J','迁移规则 A−J'),('A','A_shared','仅换 E27 逐类阈值'),('B','A','迁移分支 B−A'),('B','J','直接迁移总变化 B−J'),('C0','A','重新校准基础规则'),('C','C0','加入 E21 新分支'),('F','B','固定规则下换用重训参数'),('C','F','恢复 E21 选轮和规则'),('C','B','重训和校准 C−B'),('C','J','独立重训总变化 C−J'),('C','V_R','C−E27C-R')]:
        s.append("| "+nm+" | "+" | ".join(f"{gain(a,b,k):+.3f}" for k in ('macro_f1','AP50','AP75','mIoU','mean'))+f" | {gain(a,b,s='review'):+.3f} | {interval(a,b,'review')} |")
    add("\n".join(s))
    add("F 与 C 共用训练过程，F 的区域训练候选来自 C 的前序阶段。F 沿用 E27 的轮次和融合规则，小框排序器基于 E21 重新拟合。B 与 C 的区别同时涉及分支权重、排序器、选轮和推理规则，不能归为单一因素。")
    add("## 平行路线的综合分")
    s=["| 迁移阶段 | 直接迁移 | 独立校准或重训 | E27 参照 |","|---|---:|---:|---:|"]
    for title,u,v,w in [("联合","J","J","V_J"),("NMS 0.50","NMS","NMS","V_NMS"),("共用规则","A_shared","C0_shared","V_A_shared"),("逐类阈值","A","C0","V_A"),("小目标","B_S","C_S","V_R_S"),("区域、边界及像素","B_Plus","C_Plus","V_R_Plus"),("完整分支","B","C","V_R")]:
        s.append(f"| {title} | {pct(u):.3f} | {pct(v):.3f} | {pct(w):.3f} |")
    add("\n".join(s))
    add("E21 和 E27 的联合起点均按同一套公式复跑，使用 0.60 的 NMS 和 0.50 的框内掩膜支持权重。旧报告中的不同联合规则或整数框口径不混入主表。")
    add("## 校准与运行代价")
    rule=selection['base']['classification']['rules'][0]
    det=selection['base']['detection']['recipes'][0]
    seg=selection['base']['segmentation']
    change=[f"{ZH[j]} {x:.3f} → {y:.3f}" for j,(x,y) in enumerate(zip(original_policy()['classification']['thresholds'], selection['base']['classification']['thresholds'])) if x!=y]
    add(f"C 组先在 157 张开发图上比较共用规则。分类选中的局部响应权重为 {rule['weight']}、中心为 {rule['center']}。最终检测分支的 NMS IoU 为 {det['nms']}，候选分数门槛为 {det['threshold']}。分割框内增强系数为 {seg['boost']}。")
    add("A 和 C 的分类阈值不同的类别为"+"、".join(change)+"。两组的分类融合权重也有区别，单独改变阈值的对照请看共用规则到逐类校准的变化。")
    ep=selection['epochs']
    add(f"小目标采用 {ep['P2']}。区域回归、边界修正、像素解码、距离分布检测、上下文语义和局部掩膜采用的轮次依次为 {ep['roi']}、{ep['edge']}、{ep['pixel']}、{ep['dense']}、{ep['context']}、{ep['focus']}。")
    for nm in ['S','Plus','C']:
        q=read(ROOT/(nm+'.json'))['checks']
        missing=[x for x,v in q['selected'].items() if not v]
        text=f"{nm} 阶段的检测配置中有 {q['eligible']}/{q['n']} 组通过全部预设约束。"
        if missing:text+="启用预设的回退规则，未满足 "+"、".join(missing)+"。"
        if 'mask_folds' in q:text+=f"所选分割方案在 {q['mask_folds']}/4 个开发子组改善。"
        add(text)
    s=["| 组 | 网络参数量 | 中位耗时 ms | P90 耗时 ms | 读回验证集 XML 后综合分 |","|---|---:|---:|---:|---:|"]
    for name,q in timing["groups"].items():
        xml=f"{100*ex[name]['mean']:.3f}" if name in ex else "—"
        s.append(f"| {name} | {q['parameters']:,} | {q['median_ms']:.1f} | {q['p90_ms']:.1f} | {xml} |")
    add("\n".join(s))
    add("同机预热后轮换四组，用相同 48 张训练图测量单图推理和后处理，排除加载与读写。三组验证包各 650 份文件，整数框换算使用取整坐标并与尚未分配的目标匹配。")
    add("## 证据边界")
    add("本轮只用训练集和验证集。1,258 张训练图更新新增分支及拟合小框排序器。157 张开发图用于选型，158 张在锁定后用于内部复核。验证集综合分由合并后的指标重算。配对重采样以图片为单位，固定种子 42，重复 5,000 次，区间未校正选型偏差。历史流程曾使用验证集，且早期实验曾查看测试成绩，本次隔离不能消除既往信息接触。")
    add("不同基础模型的训练轮次与流程也不同。C 重新校准时采用固定范围的 512 共用参数搜索，并沿用主要分支的训练轮数与最终筛选规则，未复刻所有历史探索。结果不能单独归因于蒸馏，也不能外推到独立未见数据。")
    add("[离线报告](E21三组迁移实验.html)　[详细数据](三组实验成绩.csv)　[使用与复现](使用与复现.md)")
    (ROOT/"实验结果.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")
    print("summary",len(doc))
if __name__=="__main__":run()
