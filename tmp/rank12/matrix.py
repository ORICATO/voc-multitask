"""Reconcile the archived course ablation tables using their explicit physical and inference settings."""
import csv
import json
from pathlib import Path


ROOT = Path.home() / "Desktop/报告 AND 作业/大三上（实验）/计算机视觉/大作业"
BASE = ROOT / "课程原图方法消融实验"
EXT = BASE / "含检测尺度的扩展消融"
CORE = BASE / "核心消融矩阵"
CAND = BASE / "任务头候选消融"
N = {"dev":157, "hold":158, "all":315}
WEIGHTS = ("C5 两通道", "盆栽分类偏置", "分割背景偏置 −1", "FCOS 五层尺度")
RULES = ("盆栽检测辅助分类", "其余 19 类框掩码辅助分类", "掩码重排检测框", "分类与框辅助分割")
METRICS = ("cls", "det", "seg", "score")
MATRIX_METRICS = ("macro_f1_100", "mAP50_100", "mIoU_100", "mean_100")
CAND_METRICS = ("macro_f1", "mAP50", "mIoU", "mean")
SPLITS = {"开发集":"dev","留出集":"hold","全部":"all"}
INFERENCE = {"原生":("native","0000"), "联合":("joint","1111"), "仅盆栽检测辅助":("plant_assist","1000")}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def rule_name(bits):
    if bits == "0000":
        return "原生推理"
    if bits == "1111":
        return "完整联合推理"
    return "＋".join(n for bit,n in zip(bits,RULES,strict=True) if bit=="1")


def matrix_row(row,path,lineno):
    split = row["split"]
    physical = "".join([row["c5_weight"],row["plant_bias"],row["seg_bias"],row.get("det_scale","0")])
    bits = row["inference"]
    assert bits == "".join(row[k] for k in ("plant_assist","other_class_fusion","det_rerank","seg_fusion"))
    weights = "＋".join(n for bit,n in zip(physical,WEIGHTS,strict=True) if bit=="1") or "第 21 轮原权重"
    assert int(row["n"])==N[split]
    return dict(split="course_"+split,key=f"m-{physical}-{bits}",name=f"{weights}｜{rule_name(bits)}",
                family="课程原图权重与推理消融",n=N[split],source=path.relative_to(ROOT).as_posix(),locator=f"第 {lineno} 行",
                **{k:float(row[m]) for k,m in zip(METRICS,MATRIX_METRICS,strict=True)})


def main():
    rows = []
    checked = {}
    source_counts = {}
    for path in (EXT/"matrix_256.csv", CORE/"matrix_128.csv", EXT/"main_16.csv", CORE/"main_8.csv"):
        contents = read(path)
        source_counts[path.name] = len(contents)
        for i,row in enumerate(contents,2):
            entry = matrix_row(row,path,i)
            cells = (entry["split"],entry["key"])
            if path.name == "matrix_256.csv":
                assert cells not in checked
                checked[cells] = entry
            else:
                assert all(checked[cells][k]==entry[k] for k in METRICS)
            rows.append(entry)
    assert source_counts=={"matrix_256.csv":768,"matrix_128.csv":384,"main_16.csv":48,"main_8.csv":24}
    for split in N:
        assert sum(k[0]=="course_"+split for k in checked)==256
    pair_rows=read(EXT/"fcos_paired_effects.csv")
    assert len(pair_rows)==384
    weights={r["weight"]:(r["c5_weight"]+r["plant_bias"]+r["seg_bias"]) for r in read(CORE/"matrix_128.csv")}
    for r in pair_rows:
        key_base=weights[r["weight"]]
        a,b=[checked[("course_"+r["split"],f"m-{key_base}{x}-{r['inference']}")] for x in "01"]
        for k,m in zip(METRICS,("macro_f1","mAP50","mIoU","mean"),strict=True):
            assert abs(float(r[m+"_difference_pp"])-(b[k]-a[k]))<1e-10

    csv_path = CAND/"固定候选完整评分.csv"
    json_path = CAND/"output/summary.json"
    scores = json.loads(json_path.read_bytes())["scores"]
    assert len(scores)==17
    alias = {"identity":"0000","a_single_cls_bias":"0000","b_background_minus100":"0010","a_single_det_scales":"0001"}
    max_repeat = 0.0
    for i,r in enumerate(read(csv_path),2):
        id_ = r["候选ID"]
        split = SPLITS[r["划分"]]
        mode,bits=INFERENCE[r["推理"]]
        actual=scores[id_][split][mode]
        assert actual["n"]==int(r["图像数"])==N[split]
        vals = {k:float(actual[m])*100 for k,m in zip(METRICS,CAND_METRICS,strict=True)}
        for k,field in zip(METRICS,("分类Macro-F1","检测mAP50","分割mIoU","等权综合分"),strict=True):
            assert abs(vals[k]-float(r[field]))<5.1e-9
        h_id = "a_bias_full" if id_=="a_single_seg_bias" else id_
        key = f"m-{alias[id_]}-{bits}" if id_ in alias else f"h-{h_id}-{bits}"
        if id_ in alias:
            baseline=checked[("course_"+split,key)]
            err=max(abs(vals[k]-baseline[k]) for k in METRICS)
            max_repeat=max(max_repeat,err)
            assert err < .000001,(id_,key,split,err)
        if id_=="a_single_seg_bias":
            assert all(actual[m]==scores["a_bias_full"][split][mode][m] for m in CAND_METRICS)
        rows.append(dict(split="course_"+split,key=key,name=f"{r['方法']}｜{rule_name(bits)}",
                         family="17 组固定任务头候选",n=N[split],source=csv_path.relative_to(ROOT).as_posix(),
                         locator=f"第 {i} 行；对应 output/summary.json：scores.{id_}.{split}.{mode}",**vals))
    for r in rows:
        assert abs(r["score"]-(r["cls"]+r["det"]+r["seg"])/3)<1e-8
    distinct = {r["key"] for r in rows if r["split"]=="course_all"}
    assert len(distinct)==292
    notes=[
        "256 组主矩阵含 16 种物理参数设置与 16 种推理规则组合；全量 315 张、开发 157 张和留出 158 张分别计分，每个划分 256 组，共 768 行。部分规则由真实云端前向的逐图输出配对复算，具体前向来源见 matrix_256.csv 的 evidence 列。",
        "已逐项核对 matrix_128.csv 的 384 行、main_16.csv 的 48 行及 main_8.csv 的 24 行，四项评分全部与 matrix_256.csv 对应行相同；384 行 fcos_paired_effects.csv 均等于配对行未舍入得分之差。",
        "任务头候选 17 个标签×3 种推理×3 个划分，共 153 行；显示表按八位小数保存，排名采用 output/summary.json 同记录的未舍入值。a_single_cls_bias 的分类修正为零，与 identity 合并；a_single_seg_bias 与 a_bias_full 合并。identity、a_single_det_scales、b_background_minus100 分别对应主矩阵的原权重、仅五层尺度、仅分割背景偏置减 1。",
        f"主矩阵与固定候选合并后每一划分共 292 个独立设置（256＋36），复测与主矩阵的四项评分最大绝对差为 {max_repeat:.3g} 个百分点。"
    ]
    target=Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(dict(rows=rows,notes=notes),ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(len(rows),len(distinct),max_repeat)


if __name__=="__main__":
    main()
