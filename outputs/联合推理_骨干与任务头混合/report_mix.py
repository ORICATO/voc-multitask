"""Summarize the complete paired backbone × task-head experiment on the clean validation set."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BACK = {"baseline":"原骨干", "small_thin":"小目标与细结构", "crowded":"拥挤",
        "confusion":"外观混淆", "coverage":"尺度覆盖", "imaging":"成像条件",
        "task_preserve":"跨任务保护"}
HEAD = {"none":"原任务头", "cls":"分类", "det":"检测", "seg":"分割", "cls_det":"分类＋检测",
        "cls_seg":"分类＋分割", "det_seg":"检测＋分割", "all_heads":"分类＋检测＋分割",
        "historical":"历史背景偏置＋FCOS 尺度"}
LOCAL = tuple(h for h in HEAD if h not in ("none","historical"))
KEYS = ("macro_f1", "map50", "miou", "mean")
SUBSETS = ("small_cls", "tiny_detect", "crowd_detect")
SCALARS = ("small_seg_mean_iou_pct", "weak_cls_macro_f1", "classification_fp",
           "classification_fn", "chair_as_sofa", "sofa_as_chair", "foreground_as_background")
EPS = 1e-9


def name(row):
    return f"{BACK[row['backbone']]}／{HEAD[row['heads']]}"


def diff(a, b):
    return {k: a[k] - b[k] for k in KEYS}


def validate(matrix):
    if set(matrix) != set(BACK) or any(set(matrix[b]) != set(HEAD) for b in BACK):
        raise ValueError("Expected exactly 7 backbone rows × 9 head columns")
    reference = matrix["baseline"]["none"]["targets"]
    for b, cells in matrix.items():
        for h, r in cells.items():
            if r["n"] != 315 or not all(math.isfinite(r[k]) and 0 <= r[k] <= 100 for k in KEYS):
                raise ValueError(f"Invalid image count or metric in {b}/{h}")
            if abs(r["mean"] - sum(r[k] for k in KEYS[:3]) / 3) > 1e-5:
                raise ValueError(f"Inconsistent three-task mean in {b}/{h}")
            t = r["targets"]
            if not all(math.isfinite(t[k]) for k in SCALARS) or t["small_seg_n"] != reference["small_seg_n"]:
                raise ValueError(f"Inconsistent target metrics in {b}/{h}")
            for k in SUBSETS:
                hit, n = t[k]
                if n != reference[k][1] or not 0 <= hit <= n:
                    raise ValueError(f"Inconsistent {k} denominator in {b}/{h}")


def analyze(matrix):
    validate(matrix)
    base = matrix["baseline"]["none"]
    rows = []
    for b in BACK:
        for h in HEAD:
            rec = matrix[b][h]
            bo, ho = matrix[b]["none"], matrix["baseline"][h]
            scores = {k: rec[k] for k in KEYS}
            head_gain = diff(rec, bo)
            interaction = {k: head_gain[k] - (ho[k] - base[k]) for k in KEYS}
            rows.append({"backbone":b, "heads":h, "metrics":scores, "delta_vs_baseline":diff(rec,base),
                         "delta_vs_same_backbone_only":head_gain,
                         "delta_vs_same_heads_only":diff(rec,ho), "interaction":interaction,
                         "targets":rec["targets"]})
    rows.sort(key=lambda r: -r["metrics"]["mean"])
    previous = None
    for i, r in enumerate(rows, 1):
        if previous is None or abs(previous-r["metrics"]["mean"]) > EPS:
            rank, previous = i, r["metrics"]["mean"]
        r["rank"] = rank
    mixed = [r for r in rows if r["backbone"] != "baseline" and r["heads"] in LOCAL]
    hist = [r for r in rows if r["backbone"] != "baseline" and r["heads"] == "historical"]
    single = [r for r in rows if (r["backbone"] != "baseline" and r["heads"] == "none")
              or (r["backbone"] == "baseline" and r["heads"] in ("cls","det","seg"))]
    head_only = [r for r in rows if r["backbone"] == "baseline" and r["heads"] in LOCAL]
    back_only = [r for r in rows if r["backbone"] != "baseline" and r["heads"] == "none"]
    def leaders(group):
        top = group[0]["metrics"]["mean"]
        return [r for r in group if abs(r["metrics"]["mean"] - top) <= EPS]
    def count_sign(values):
        return {"above":sum(x>EPS for x in values),"equal":sum(abs(x)<=EPS for x in values),
                "below":sum(x< -EPS for x in values)}
    effects = {}
    for h in list(HEAD)[1:]:
        cells = [r for r in rows if r["heads"]==h]
        gains = [r["delta_vs_same_backbone_only"]["mean"] for r in cells]
        effects[h] = {"baseline_effect":diff(matrix["baseline"][h],base),
                      "mean_paired_effect_7_backbones":sum(gains)/len(gains),
                      "range_7_backbones":[min(gains),max(gains)], "count_7_backbones":count_sign(gains)}
    mixed_counts = {
        "vs_baseline":count_sign([r["delta_vs_baseline"]["mean"] for r in mixed]),
        "vs_better_matched_side":count_sign([min(r["delta_vs_same_backbone_only"]["mean"],
                                                 r["delta_vs_same_heads_only"]["mean"]) for r in mixed]),
        "vs_best_single_element":count_sign([r["metrics"]["mean"]-single[0]["metrics"]["mean"] for r in mixed]),
        "interaction":count_sign([r["interaction"]["mean"] for r in mixed])}
    best = {"all":leaders(rows), "single_element":leaders(single), "backbone_only":leaders(back_only),
            "heads_only":leaders(head_only), "mixed":leaders(mixed), "historical_mixed":leaders(hist),
            "all_mixed":leaders([r for r in rows if r["backbone"]!="baseline" and r["heads"]!="none"]),
            "local_56":leaders([r for r in rows if r["heads"]!="historical"])}
    return {"images":base["n"],"cells":len(rows),"mixed_cells":len(mixed),"historical_mixed_cells":len(hist),
            "single_element_count":len(single),
            "units":"percent for metrics; percentage points for differences",
            "interaction_definition":"M(b,h)-M(b,none)-M(baseline,h)+M(baseline,none)",
            "ranking_tie_tolerance_pp":EPS,"ranked":rows,"leaders":{k:[[r["backbone"],r["heads"]] for r in v] for k,v in best.items()},
            "head_effects":effects,"mixed_counts":mixed_counts}


def table(columns, rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def report(matrix, result):
    rows = result["ranked"]
    lookup = {(r["backbone"],r["heads"]):r for r in rows}
    baseline = lookup["baseline","none"]
    best = rows[0]
    best_group = lambda key: lookup[tuple(result["leaders"][key][0])]
    mx, hm, one, heads, back = [best_group(k) for k in ("mixed","historical_mixed","single_element","heads_only","backbone_only")]
    group_label = lambda k: "、".join(name(lookup[tuple(i)]) for i in result["leaders"][k])
    f = lambda v: f"{v:.4f}"
    s = lambda v: f"{v:+.4f}"
    lines = ["# 共享骨干与任务头混合权重实验",
        f"固定 315 张课程验证原图和联合推理规则，63 组实测配置中最高综合分为 **{f(best['metrics']['mean'])}**，"
        f"对应 **{group_label('all')}**。原骨干、原任务头的联合基线为 {f(baseline['metrics']['mean'])}，差值为 {s(best['delta_vs_baseline']['mean'])} 分。",
        "每行选择一种骨干，每列选择一组任务头。综合分为多标签分类 Macro-F1、检测 mAP@0.50、分割 mIoU 三项百分制得分的等权平均。比较统一使用原图。"
        "所有数字按未取整的结果计算，再显示四位小数。该验证集已用于历史方法比较，数据中没有隐藏测试集成绩。",
        "## 63 组的综合分",
        table(["骨干／编辑的任务头",*HEAD.values()],[[label,*(f(matrix[b][h]["mean"]) for h in HEAD)] for b,label in BACK.items()]),
        "## 综合排名前五",
        table(["名次","组合","分类 Macro-F1","检测 mAP50","分割 mIoU","综合","相对原模型联合"],
              [[r["rank"],name(r),*(f(r["metrics"][k]) for k in KEYS),s(r["delta_vs_baseline"]["mean"])]
               for r in rows if r["rank"]<=5]),
        "## 单独编辑与对应组合",
        f"9 种只改一个部分的方案包含 6 种骨干编辑和 3 种单头编辑。最高为 {group_label('single_element')}，"
        f"综合 {f(one['metrics']['mean'])}。6 种仅改骨干方案中最高为 {group_label('backbone_only')}，"
        f"综合 {f(back['metrics']['mean'])}。骨干固定时，7 种非空任务头子集中最高为 {group_label('heads_only')}，综合 {f(heads['metrics']['mean'])}。",
        f"42 组同时改骨干和本轮局部任务头的方案中，最高为 {group_label('mixed')}，综合 {f(mx['metrics']['mean'])}，"
        f"相对最佳单项为 {s(mx['metrics']['mean']-one['metrics']['mean'])} 分。下表固定该混合组合所用的骨干和头子集，分别列出四个对照。",
        table(["对应版本","组合","分类","检测","分割","综合","相对联合基线"],
              [[tag,name(r),*(f(r['metrics'][k]) for k in KEYS),s(r['delta_vs_baseline']['mean'])]
               for tag,r in (("联合基线",baseline),("仅同一骨干",lookup[mx["backbone"],"none"]),
                             ("仅同一组头",lookup["baseline",mx["heads"]]),("两侧同时编辑",mx))]),
        f"同一混合组合相对仅编辑对应骨干为 {s(mx['delta_vs_same_backbone_only']['mean'])} 分，相对仅编辑对应任务头为 "
        f"{s(mx['delta_vs_same_heads_only']['mean'])} 分。两侧同时编辑与各自增量相加的差为 {s(mx['interaction']['mean'])} 分。",
        "## 七种任务头子集的配对主效应",
        "“原骨干增量”比较原骨干下的该组头与原任务头。其余三列以七种骨干分别作同骨干配对，最后等权平均并给出范围。"]
    effects=[]
    for h in LOCAL:
        e=result['head_effects'][h]
        n = e["count_7_backbones"]
        effects.append([HEAD[h],*(s(e["baseline_effect"][k]) for k in KEYS),
                        s(e["mean_paired_effect_7_backbones"])," 至 ".join(s(x) for x in e["range_7_backbones"]),
                        f"{n['above']}／{n['equal']}／{n['below']}"])
    lines.append(table(["头子集","原骨干分类增量","原骨干检测增量","原骨干分割增量","原骨干综合增量",
                        "七骨干综合增量均值","七骨干最小至最大","提高／持平／降低"],effects))
    mixed = [r for r in rows if r["backbone"]!="baseline" and r["heads"] in LOCAL]
    top_i = sorted(mixed,key=lambda r:-r['interaction']['mean'])
    cs = result["mixed_counts"]
    def signs(k):
        v = cs[k]
        return f"{v['above']} 组高于、{v['equal']} 组持平、{v['below']} 组低于"
    lines += ["## 骨干与任务头的交互",
        "对每一项指标计算 I = 混合 − 仅同一骨干 − 仅同一组头 ＋ 联合基线。I 为正表示观测到的变化超过两侧单独变化之和，其大小也会受分类阈值、检测排序、像素标签和指标的非线性影响。",
        f"42 组混合中，{signs('vs_baseline')}原模型联合基线；{signs('vs_better_matched_side')}该组合两项对应单侧对照中的较高分。"
        f"综合交互有 {cs['interaction']['above']} 组为正、{cs['interaction']['equal']} 组为零、{cs['interaction']['below']} 组为负。"
        "下表按综合交互两端各取三组，同时列出绝对得分。",
        table(["组合","综合","综合交互","分类交互","检测交互","分割交互"],
              [[name(r),f(r['metrics']['mean']),s(r['interaction']['mean']),*(s(r['interaction'][k]) for k in KEYS[:3])]
               for r in top_i[:3]+list(reversed(top_i[-3:]))]),
        "## 定向子集与错误构成",
        "小目标分类按同类最大真值框占原图不足 5% 分组；极小检测框面积不足原图 1%；重叠框至少有一半面积被另一真值框覆盖。"
        "两类检测子集均按分数和 IoU 至少 0.50 计命中。小面积分割按非困难像素中真值占比不足 1% 的图像－类别等权统计 IoU。"]
    picked = [baseline,one,heads,lookup[mx["backbone"],"none"],lookup["baseline",mx["heads"]],mx,
              lookup["baseline","historical"],hm,best]
    chosen = list({(r["backbone"],r["heads"]):r for r in picked}.values())
    targets=[]
    for r in chosen:
        t = r["targets"]
        targets.append([name(r),*["/".join(map(str,t[k])) for k in SUBSETS],
                        f(t["small_seg_mean_iou_pct"]),t["classification_fp"],t["classification_fn"],
                        t["chair_as_sofa"],t["sofa_as_chair"]])
    lines.extend([table(["组合","小目标分类","极小框","重叠框","小面积平均 IoU（%）","分类误报","分类漏报",
                         "椅子→沙发像素","沙发→椅子像素"],targets)])
    d=[mx["targets"][k][0]-baseline["targets"][k][0] for k in SUBSETS]
    lines += [f"最高分混合组合比原模型联合基线的小目标分类、极小框检测和重叠框检测分别净增 {d[0]:+d}、{d[1]:+d}、{d[2]:+d} 个命中。"
              f"小面积分割覆盖 {baseline['targets']['small_seg_n']} 个图像－类别。汇总记录只提供各组命中总数，不能分解同一目标的找回与新增漏报。",
              "## 历史偏置与检测尺度在本轮的复测",
              "历史《课程原图方法消融实验报告》的 85.4258 分来自分割背景偏置减 1、调整 FCOS 五层回归尺度并采用联合推理。"
              f"本轮第九列对这一组任务头参数重新推理，原骨干下测得 {f(matrix['baseline']['historical']['mean'])}。"
              "其余六行把同样的参数与六种骨干编辑逐一搭配。这里的七项全部计入本轮 63 组排名，旧报告数字仅作复核参照。",
              table(["骨干","历史头综合","相对同骨干原头","相对原骨干历史头","综合交互"],
                    [[BACK[b],f(r["metrics"]["mean"]),s(r["delta_vs_same_backbone_only"]["mean"]),
                      s(r["delta_vs_same_heads_only"]["mean"]),s(r["interaction"]["mean"])]
                     for b in BACK for r in [lookup[b,"historical"]]]),
              f"六组历史头与编辑骨干的组合中最高为 {group_label('historical_mixed')}，综合 {f(hm['metrics']['mean'])}。"
              f"它与 42 组本轮局部编辑混合的最高分之差为 {s(hm['metrics']['mean']-mx['metrics']['mean'])} 分。"
              f"该历史头混合相对原骨干搭配历史头为 {s(hm['delta_vs_same_heads_only']['mean'])} 分。",
              "mix_metrics.json 保存每格的实测汇总。mix_ranking.json 保存全部 63 格的原始指标、相对两种同项对照的变化、分任务交互、子集指标与并列名次。"]
    return "\n\n".join(lines)+"\n"


def write(path, text):
    temp = path.with_suffix(path.suffix+".partial")
    temp.write_text(text,encoding="utf-8")
    temp.replace(path)


def generate(path, out_dir=None):
    path = Path(path)
    directory = Path(out_dir) if out_dir else path.parent
    directory.mkdir(parents=True,exist_ok=True)
    matrix = json.loads(path.read_bytes())
    result = analyze(matrix)
    body = report(matrix,result)
    write(directory/"mix_ranking.json",json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    write(directory/"骨干与任务头混合实验报告.md",body)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=HERE/"mix_metrics.json")
    parser.add_argument("--out-dir",type=Path)
    args=parser.parse_args()
    result=generate(args.input,args.out_dir)
    print(f"Paired {result['cells']} configurations; local mixed {result['mixed_cells']}; historical mixed {result['historical_mixed_cells']}")
