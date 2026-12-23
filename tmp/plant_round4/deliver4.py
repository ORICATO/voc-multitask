"""Verify and install the Cloud Studio development-selection experiment."""
import hashlib
import json
import math
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
COURSE = Path("大作业")
DEST = COURSE/"小盆栽误报约束_特征诊断与权重编辑"
PREV = COURSE/"原图盆栽识别_权重编辑与检测辅助"/"results"
BASE = HERE.parent/"epoch21_cloud_review"/"best_epoch21_model.pth"
sys.path.insert(0,str(HERE.parent/"clean_plant3"))
from checkpoint_io import restore_layout


def check(ok, text):
    if not ok:
        raise ValueError(text)


def file_hash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rescore(rows, ids, reported, original=None):
    check([x["id"] for x in rows]==ids and len(set(ids))==len(ids), "IDs/order")
    changes = {k: [] for k in ("new_fp","removed_fp","gained_tp","lost_tp","gained_small","lost_small")}
    counts = dict(tp=0,fp=0,fn=0,tn=0,ignored=0,small_n=0,small_tp=0)
    class_counts = [[0,0,0] for _ in range(20)]
    for i,r in enumerate(rows):
        labels, probs = r["labels"],r["probs"]
        check(len(labels)==len(probs)==20 and all(y in (-1,0,1) for y in labels)
              and all(0<=v<=1 for v in [*probs,r["det"]]), "classes/probabilities")
        preds = [v>=.5 for v in probs]
        preds[15] |= r["det"]>=.5
        y,p = labels[15],preds[15]
        check(y==r["label"] and probs[15]==r["prob"] and p==r["decision"], "fusion rule")
        for cnt, gt, guess in zip(class_counts, labels, preds):
            cnt[0] += gt==1 and guess
            cnt[1] += gt==-1 and guess
            cnt[2] += gt==1 and not guess
        if y == 0:
            counts["ignored"] += 1
        else:
            key = ("tp" if p else "fn") if y==1 else ("fp" if p else "tn")
            counts[key] += 1
        if r["small"]:
            check(y==1 and 0<r["max_gt_area_fraction"]<.05,"small positive")
            counts["small_n"] += 1
            counts["small_tp"] += p
        if original is not None:
            b=original[i]
            check(b["labels"]==labels and b["small"]==r["small"] and
                  b["max_gt_area_fraction"]==r["max_gt_area_fraction"],"label or geometry changed")
            if y!=0 and b["decision"]!=p:
                cat=("new_fp" if p else "removed_fp") if y==-1 else ("gained_tp" if p else "lost_tp")
                changes[cat].append(r["id"])
                if r["small"]:
                    changes["gained_small" if p else "lost_small"].append(r["id"])
    m=reported["plant"]
    check(all(m[k]==v for k,v in counts.items()),"plant count mismatch")
    tp,fp,fn=counts["tp"],counts["fp"],counts["fn"]
    check(math.isclose(2*tp/max(1,2*tp+fp+fn),m["f1"],abs_tol=1e-12),"plant F1")
    macro=sum(2*t/max(1,2*t+f+n) for t,f,n in class_counts)/20
    tasks=reported["tasks"]
    check(math.isclose(macro,tasks["macro_f1"],abs_tol=1e-12),"macro F1")
    check(math.isclose(tasks["mean"],(macro+tasks["mAP50"]+tasks["mIoU"])/3,abs_tol=1e-12),"task mean")
    return changes


def key_for(c):
    p=c["plant"]
    return (-p["small_tp"],p["fp"],-p["tp"],c["norm"],c["name"])


def check_diag(d, baseline):
    missed = [x["id"] for x in baseline if x["small"] and not x["decision"]]
    check([c["id"] for c in d["cases"]]==missed and len(missed)==d["n_missed"],"diagnosis image IDs")
    n=0
    for c in d["cases"]:
        a=c["c5_actual"]
        yes=a["image_logit"]<0 and a["roi"]>=0 and a["roi"]>a["matched_bg"]
        check(yes==c["pool_evidence"] and a["reconstruction_error"]<1e-4 and a["mixture_error"]<1e-4,
              "GAP criterion or reconstruction")
        n+=yes
    check(n==d["n_pool_evidence"] and d["route"]==("pool" if missed and 2*n>=len(missed) else "backbone"),
          "diagnosis target")


def verify(archive, stage):
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, "archive CRC")
        names=[i.filename for i in z.infolist() if not i.is_dir()]
        check(len(names)==len(set(names)), "duplicate ZIP members")
        for n in names:
            check((n in ("cloud.log","launch.sh","run4.py","editor4.py","diagnostic4.py") or
                  (n.startswith("output/candidate_patches/dev_edit_") and n.count("/")==2 and n.endswith(".pt")) or
                  (n.startswith("output/") and n.count("/")==1 and n.endswith((".json",".cpd"))))
                  and ".." not in n and "\\" not in n and ":" not in n, "unexpected ZIP path "+n)
            path=stage/n
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(z.read(n))
    out=stage/"output"
    read=lambda n:json.loads((out/(n+".json")).read_bytes())
    protocol,diag,selection,final=map(read,("protocol","diagnosis","selection","final"))
    check(protocol["thresholds"]=={"classification":.5,"detection":.5} and protocol["precision"]=="FP32","protocol")
    check(set(protocol["source"])=={"run4.py","editor4.py","diagnostic4.py"},"source manifest")
    for n,h in protocol["source"].items():
        check(file_hash(stage/n)==h,"source SHA "+n)
    check(file_hash(BASE)==protocol["baseline_sha256"],"base SHA")
    check(file_hash(PREV/"split.json")==protocol["split_sha256"],"split SHA")
    orig_split=json.loads((PREV/"split.json").read_bytes())
    dev,hold=protocol["dev_ids"],protocol["hold_ids"]
    train=protocol["train_ids"]
    check(dev==orig_split["dev"] and hold==orig_split["hold"] and len(dev)==157 and len(hold)==158
          and not set(dev).intersection(hold) and len(set(train))==len(train)==1258
          and not (set(dev)|set(hold)).intersection(train)
          and protocol["diagnostic_calibration_ids"]==orig_split["train_calibration"]
          and set(protocol["diagnostic_calibration_ids"])<=set(train),"locked split")
    check(file_hash(out/"selection.json")==final["selection_sha256"],"selection SHA")
    log=(stage/"cloud.log").read_text(encoding="utf-8")
    check("ROUND4_DONE " in log and ("SEALED "+selection["selected"]+" "+final["selection_sha256"]) in log,"log")
    base=read("dev_baseline_rows")
    ref=selection["baseline"]
    rescore(base,dev,ref)
    check_diag(diag,base)
    check(selection["route"]==diag["route"],"selected layer")
    candidates=selection["candidates"]
    check(0<len(candidates)<=12 and len(set(c["name"] for c in candidates))==len(candidates),"grid")
    for i,c in enumerate(candidates):
        check(c["index"]==i and c["tag"]==f"dev_edit_{i:02}","candidate index")
        if "patch_sha256" in c:
            check(file_hash(out/"candidate_patches"/(c["tag"]+".pt"))==c["patch_sha256"],"candidate patch")
        change=rescore(read(c["tag"]+"_rows"),dev,c,base)
        check(change==c["relative"] and c["eligible"]==(
              c["plant"]["fp"]<=ref["plant"]["fp"] and c["plant"]["small_tp"]>ref["plant"]["small_tp"]),
              "eligibility or flips "+c["name"])
    eligible=[c for c in candidates if c["eligible"]]
    best=min(eligible,key=key_for) if eligible else None
    check(selection["selected"]==(best["name"] if best else "baseline") and final["dev_success"]==bool(best),
          "winner or baseline fallback")
    if best:
        test=final["hold"]
        base_hold=read("hold_baseline_rows")
        rescore(base_hold,hold,test["baseline"])
        check(rescore(read("hold_selected_rows"),hold,test["selected"],base_hold)==test["relative"],"hold flips")
        cp=final["checkpoint"]
        check((cp["layout"],cp["name"])==("selected_transfer.cpd","round4_edited.pt"),"checkpoint names")
        restored=restore_layout(BASE,out/cp["layout"],out/cp["name"])
        check(restored["edited_sha256"]==cp["sha256"] and file_hash(out/cp["name"])==cp["sha256"],"checkpoint SHA")
    else:
        check(final["hold"] is None and final["checkpoint"] is None,"fallback outputs")
    return protocol,diag,selection,final,best


def image_link(iid):
    rel=f"../VOCdataset/trainval/trainval_images/{iid}.jpg"
    check((DEST/rel).is_file() or (COURSE/"VOCdataset/trainval/trainval_images"/(iid+".jpg")).is_file(),"original image")
    return f"[{iid}]({rel})"


def task_rows(method,result):
    p,t=result["plant"],result["tasks"]
    return (f"| {method} | {p['small_tp']}/{p['small_n']} | {p['tp']} / {p['fp']} / {p['fn']} | "
            f"{p['f1']:.4f} | {t['macro_f1']:.4f} | {t['mAP50']:.4f} | {t['mIoU']:.4f} |")


def render(protocol,d,sel,final,best):
    ref=sel["baseline"]
    end=datetime.fromisoformat(final["finished"]).astimezone(timezone(timedelta(hours=8)))
    begin=datetime.fromisoformat(protocol["started"]).astimezone(timezone(timedelta(hours=8)))
    target="C5 平均池化后的盆栽分类器权重与偏置" if d["route"]=="pool" else "C4 最后一个模块的 MLP 输出权重"
    lines=["# 小盆栽的特征诊断与受限权重编辑","",
        (f"开发集达到目标。选中 `{best['name']}`，小盆栽由 {ref['plant']['small_tp']}/{ref['plant']['small_n']} "
         f"变为 {best['plant']['small_tp']}/{best['plant']['small_n']}，误报由 {ref['plant']['fp']} 变为 {best['plant']['fp']}。"
         if best else f"开发集共有 {len(sel['candidates'])} 个编辑候选，均未同时满足误报不增加、小盆栽命中数提高两项条件。最终保留原方案。"),
        "",f"本轮于北京时间 {begin:%Y-%m-%d %H:%M:%S} 至 {end:%H:%M:%S} 在 Cloud Studio 完成，"
        f"使用 {protocol['gpu']}、PyTorch {protocol['torch']} 和 FP32。以第 21 轮原骨干配合检测辅助为对照，"
        "每张图取同一模型的分类和检测输出，两个阳性阈值均为 0.5。小目标指盆栽正例中最大盆栽标注框面积小于有效图像面积的 5%。",
        "", "## 特征在哪里变弱","",
        f"开发集有 {d['n_missed']} 张小盆栽被原方案漏报。其中 {d['n_pool_evidence']} 张的 C5 盆栽框内平均分类 logit 非负且高于等面积背景，"
        f"整图平均后的 logit 却为负。预设判据要求至少半数漏报满足该条件才编辑分类头，本轮据此选择{target}。",
        "", "下表 C5 的三个 logit 直接来自原分类头，零对应分类概率 0.5。两层探针仅用训练集标定。"
        f"在 {d['n_train_positive']} 张训练正例中用可配对的前景与等面积背景估计方向，另在 {d['n_train_negative']} 张难负图上各取九个面积为原图 1/64 的区域。"
        "探针分为各自负例区域分布的标准差单位；每格两数依次为盆栽框内、等面积背景，不能据此比较不同层的绝对特征强度。",
        "", "| 开发集原图 | 框占比 | C4 探针 框/背景 | C5 探针 框/背景 | C5 框内 logit | 等面积背景 logit | 整图 logit | 符合池化削弱判据 |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in d["cases"]:
        c4,c5=c["stages"]["C4"],c["stages"]["C5"]
        a=c["c5_actual"]
        lines += [f"| {image_link(c['id'])} | {c['box_fraction']:.2%} | {c4['roi']:.2f} / {c4['matched_bg']:.2f} | "
                  f"{c5['roi']:.2f} / {c5['matched_bg']:.2f} | {a['roi']:.2f} | {a['matched_bg']:.2f} | "
                  f"{a['image_logit']:.2f} | {'是' if c['pool_evidence'] else '否'} |"]
    q=d["calibration"]
    lines+=["",f"C4 有 {q['C4']['n_foreground_background_pairs']} 组可比较的前景与背景，C5 有 {q['C5']['n_foreground_background_pairs']} 组。"
            f"各层校准难负图区域的第 95 百分位分数分别为 {q['C4']['negative_q95_z']:.2f} 和 {q['C5']['negative_q95_z']:.2f}。"
            "同层框内分数既超过该层第 95 百分位、又高于本图匹配背景时，记录为有局部探针响应。"]
    patterns = [("both","两层均达到参照条件"),("C4_only","仅 C4 达到参照条件"),
                ("C5_only","仅 C5 达到参照条件"),("neither","两层均未达到参照条件")]
    for key, desc in patterns:
        ids=[c["id"] for c in d["cases"] if c["probe_pattern"]==key]
        if ids:
            lines+=["",desc+"的图像为 "+"、".join(image_link(x) for x in ids)+"。"]
    lines+=["","框内分数可能受感受野内背景影响，探针响应较弱也可能反映探针本身的局限。"
            "这里的框仅供诊断与训练数据校准，部署推理使用整图。","",
            "## 开发集上的编辑与选择","",
            ("池化分支保留原空间平均算子，只改盆栽类别的一行权重与一个偏置。roi 候选使用训练框内外特征差，"
             "small_gap 使用小目标加权的整图特征差，local_teacher 用整图平均特征近似局部响应最高 5% 区域的平均分。"
             "每类分别与原权重混合，再用训练负例分数确定偏置。"
             if d["route"]=="pool" else "骨干分支根据训练盆栽框与背景的特征差选出 C4 最后模块的八个 MLP 通道，"
                 "用配对前景、背景及负例特征得到输出权重的秩一更新，比较两种难负例惩罚和四种增益。"),"",
            "权重编辑候选只从训练图像和标签构造。先筛出小目标命中数高于对照且误报总数不超过对照的方案。"
            "如有多个，再依次优先小目标命中更多、误报更少、盆栽总命中更多、改动范数更小和候选名称字典序更早。"
            "误报总数允许新增与消除相抵，两者分别列出。","",
            "| 方案 | 小目标命中 | TP / FP / FN | 盆栽 F1 | 新增/消除误报 | 找回/丢失正例 | 达标 |",
            "|---|---:|---:|---:|---:|---:|---|"]
    p=ref["plant"]
    lines += [f"| 对照 | {p['small_tp']}/{p['small_n']} | {p['tp']} / {p['fp']} / {p['fn']} | {p['f1']:.4f} | 0 / 0 | 0 / 0 | — |"]
    for c in sel["candidates"]:
        p,g=c["plant"],c["relative"]
        lines += [f"| `{c['name']}` | {p['small_tp']}/{p['small_n']} | {p['tp']} / {p['fp']} / {p['fn']} | "
                  f"{p['f1']:.4f} | {len(g['new_fp'])} / {len(g['removed_fp'])} | {len(g['gained_tp'])} / {len(g['lost_tp'])} | "
                  f"{'是' if c['eligible'] else '否'} |"]
    header=["| 方案 | 小目标命中 | TP / FP / FN | 盆栽 F1 | 20 类宏 F1 | 检测 mAP50 | 分割 mIoU |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    if best:
        for split,reference,edit,change in [("开发集 157 张",ref,best,best["relative"]),
                   ("复用留出集 158 张",final["hold"]["baseline"],final["hold"]["selected"],final["hold"]["relative"])]:
            lines += ["",f"### {split}","","",*header,task_rows("原方案",reference),task_rows("选中编辑",edit)]
            for key,desc in [("gained_small","新找回的小盆栽"),("lost_small","新漏掉的小盆栽"),
                             ("new_fp","新增误报"),("removed_fp","消除误报")]:
                lines+=["",desc+"为 "+("、".join(image_link(x) for x in change[key]) or "0 张")+"。"]
        cp=final["checkpoint"]
        lines+=["",f"[选中方案完整检查点](output/{cp['name']}) 的 SHA-256 为 `{cp['sha256']}`。"]
    else:
        lines+=["","### 复用留出集 158 张","","本轮没有符合条件的编辑模型，按预定规则止于开发集选择。留出集未另行推理。"]
    lines+=["","## 如何解读结果","","开发集参与诊断和选参，小目标样本少。留出划分来自课程原验证集，已在前序轮次中查看，"
            "适合检验已选方案在同一课程数据上的表现。对新图片的效果仍需独立数据验证。20 类宏 F1 与盆栽成绩已从各图输出重算，"
            "检测和分割指标取自本轮原模型解码与标注比对的云端汇总。","",
            "[云端日志](cloud.log) · [诊断逐图数据](output/diagnosis.json) · [全部候选及翻转图像](output/selection.json) · "
            "[运行最终汇总](output/final.json) · [输入与环境](output/protocol.json) · [编辑源码](editor4.py) · [运行入口](run4.py)"]
    return "\n".join(lines)+"\n"


def main():
    archive=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"retrieved.zip"
    with tempfile.TemporaryDirectory(prefix="round4_verify_",dir=COURSE) as temp:
        stage=Path(temp)/"delivery"
        stage.mkdir()
        info=verify(archive,stage)
        (stage/"实验报告.md").write_text(render(*info),encoding="utf-8")
        if DEST.exists():
            for src in stage.rglob("*"):
                if src.is_file():
                    dst=DEST/src.relative_to(stage)
                    check(dst.is_file() and file_hash(src)==file_hash(dst),"existing delivery differs: "+str(dst))
        else:
            stage.rename(DEST)
    print(DEST/"实验报告.md")


if __name__=="__main__":
    main()
