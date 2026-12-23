"""Verify the supplementary run, reconstruct its selected checkpoint and report all controls."""
import json
import math
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from deliver4 import BASE, COURSE, DEST, HERE, PREV, check, file_hash, key_for, rescore, restore_layout, task_rows


TARGET = DEST / "补充实验"
LABELS = {"baseline": "原权重", "head": "池化后分类头", "spatial": "池化前 C5 骨干"}
BIAS = {"original_bias": "沿用原方案偏置", "dev_negative_bias": "开发负例校准偏置"}


def load(p):
    return json.loads(p.read_bytes())


def extract(archive, stage):
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, "ZIP CRC")
        seen = set()
        for i in z.infolist():
            if i.is_dir():
                continue
            n = i.filename
            check(n not in seen and (n in ("cloud.log","launch.sh","extra4.py","spatial4.py") or
                  re.fullmatch(r"output/[A-Za-z0-9_]+\.(?:json|cpd)", n)), "ZIP path "+n)
            seen.add(n)
            p=stage/n
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(z.read(i))


def verify_checkpoint(out, cp, best):
    import torch
    check((cp["layout"],cp["name"])==("selected_transfer.cpd","extra_edited.pt"),"model filenames")
    meta=restore_layout(BASE,out/cp["layout"],out/cp["name"])
    check(meta["edited_sha256"]==cp["sha256"]==file_hash(out/cp["name"]), "model SHA")
    edited=torch.load(out/cp["name"],map_location="cpu",weights_only=True)
    original=torch.load(BASE,map_location="cpu",weights_only=True)["model"]
    state=edited["model"]
    check(edited["candidate"]==best["name"] and edited["source_sha256"]==file_hash(BASE)
          and edited["source_epoch"]==21 and state.keys()==original.keys(),"saved model metadata")
    squared=0.
    for k,t in state.items():
        src=original[k]
        check(t.shape==src.shape and t.dtype==src.dtype, "state layout "+k)
        if torch.equal(t,src):
            check(best["parameters"].get(k,0)==0,"missing change "+k)
            continue
        diff=t.double()-src.double()
        check(int(torch.count_nonzero(diff))==best["parameters"].get(k),"state count "+k)
        squared+=float(diff.square().sum())
    check(math.isclose(math.sqrt(squared),best["norm"],rel_tol=1e-10,abs_tol=1e-7),"model norm")


def verify(stage):
    out=stage/"output"
    first=DEST/"output"
    proto,sel,fin=[load(out/(k+".json")) for k in ("protocol","selection","final")]
    old_proto,old_sel,old_fin=[load(first/(k+".json")) for k in ("protocol","selection","final")]
    check(not old_fin["dev_success"] and old_fin["hold"] is None and old_sel["route"]=="pool","first run gate")
    check(proto["first_selection_sha256"]==file_hash(first/"selection.json")==old_fin["selection_sha256"],"first lock")
    for name in ("extra4.py","spatial4.py"):
        check(file_hash(stage/name)==proto["source"][name]==file_hash(HERE/name),"code "+name)
    split=load(PREV/"split.json")
    dev,hold=proto["dev_ids"],proto["hold_ids"]
    check(file_hash(BASE)==proto["baseline_sha256"]==old_proto["baseline_sha256"],"baseline SHA")
    check(file_hash(PREV/"split.json")==proto["split_sha256"]==old_proto["split_sha256"],"split SHA")
    check(dev==split["dev"]==old_proto["dev_ids"] and hold==split["hold"]==old_proto["hold_ids"] and
          proto["diagnostic_calibration_ids"]==split["train_calibration"] and
          len(dev)==157 and len(hold)==158 and not (set(dev)&set(hold)), "sample split")
    check(proto["thresholds"]=={"classification":.5,"detection":.5} and proto["precision"]=="FP32","protocol")
    check(file_hash(out/"selection.json")==fin["selection_sha256"],"selection SHA")
    log=(stage/"cloud.log").read_text(encoding="utf-8").splitlines()
    sealed="SEALED "+sel["selected"]+" "+fin["selection_sha256"]
    check(sealed in log and "EXTRA4_DONE "+str(fin["dev_success"])+" "+fin["finished"] in log,"log completion")
    base=load(out/"dev_baseline_rows.json")
    ref=sel["baseline"]
    rescore(base,dev,ref)
    check(ref["plant"]==old_sel["baseline"]["plant"] and (ref["plant"]["fp"],ref["plant"]["small_tp"])==(4,2),"baseline")
    rows_by_name={}
    previous={c["name"]:c for c in old_sel["candidates"]}
    candidates=sel["candidates"]
    repeated=set()
    for i,c in enumerate(candidates):
        name,tag=c["name"],c["tag"]
        check(name not in rows_by_name and c["index"]==i and tag==f"dev_edit_{i:02}","index")
        rows=load(out/(tag+"_rows.json"))
        changes=rescore(rows,dev,c,base)
        check(changes==c["relative"] and c["eligible"]==(c["plant"]["small_tp"]>2 and c["plant"]["fp"]<=4),"eligibility "+name)
        line=f"EXTRA_SCORE {name} {c['plant']['small_tp']} {c['plant']['fp']} {c['eligible']}"
        check(line in log and log.index(line)<log.index(sealed),"candidate log "+name)
        if c["kind"]=="original_bias":
            if c["family"]=="head":
                old=previous[name]
                check(rows==load(first/(old["tag"]+"_rows.json")) and c["plant"]==old["plant"] and c["tasks"]==old["tasks"]
                      and c["source"]=="first_stage_"+old["tag"]+"_"+old["patch_sha256"],"first-stage duplicate "+name)
                repeated.add(name)
            elif c["family"]=="baseline":
                check(rows==base and c["norm"]==0 and name=="baseline","identity")
        else:
            check(c["kind"]=="dev_negative_bias" and name==c["direction"]+"__budget","bias candidate")
            raw=rows_by_name[c["direction"]]
            for b,r in zip(raw,rows):
                check(b["det"]==r["det"] and all(b["probs"][j]==r["probs"][j] for j in range(20) if j!=15),
                      "bias calibration changed another output")
            ci=c["calibration"]
            mandatory=sum(x["label"]==-1 and x["det"]>=.5 for x in raw)
            check(ci["budget"]==4 and ci["detection_only_fp"]==mandatory and ci["classifier_fp_slots"]==4-mandatory
                  and c["plant"]["fp"]<=4, "negative budget")
        rows_by_name[name]=rows
    check(repeated==set(previous) and len(repeated)==12,"repeated directions")
    ranked=sorted(candidates,key=lambda c:(not c["eligible"],*key_for(c)))
    best=ranked[0] if ranked and ranked[0]["eligible"] else None
    check(sel["selected"]==(best["name"] if best else "baseline") and fin["dev_success"]==bool(best),"selection")
    if best:
        v=sel["verified_development"]
        vr=load(out/"dev_verified_rows.json")
        check(rescore(vr,dev,v,base)==best["relative"] and v["plant"]==best["plant"],"development re-forward")
        check(max(abs(a["prob"]-b["prob"]) for a,b in zip(vr,rows_by_name[best["name"]]))<2e-5,
              "candidate head vs full inference")
        for line in ("SCORED hold_baseline ", "SCORED hold_selected "):
            check(any(l.startswith(line) for l in log[log.index(sealed)+1:]),"hold before selection or absent")
        h=fin["hold"]
        hb=load(out/"hold_baseline_rows.json")
        rescore(hb,hold,h["baseline"])
        check(rescore(load(out/"hold_selected_rows.json"),hold,h["selected"],hb)==h["relative"],"hold")
        verify_checkpoint(out,fin["checkpoint"],best)
    else:
        check(fin["hold"] is None and fin["checkpoint"] is None and sel["verified_development"] is None,"fallback")
    return proto,sel,fin,ranked,best


def render(proto,sel,fin,ranked,best):
    ref=sel["baseline"]
    lines=["# 小盆栽误报约束实验结论",""]
    if best:
        p=best["plant"]
        lines += [f"开发集达标。选中 `{best['name']}`，小盆栽由 2/6 变为 {p['small_tp']}/6，盆栽误报由 4 张变为 {p['fp']} 张。"]
    else:
        lines += ["补充实验的候选均未同时达到小盆栽命中超过 2/6、误报不超过 4 张的目标。保留第 21 轮原权重配合检测辅助。"]
    lines += ["",f"Cloud Studio 使用 {proto['gpu']}、PyTorch {proto['torch']}、FP32。"
              "分类概率与最高盆栽检测分任一达到 0.5 即判阳性。原权重、分类头和骨干三个系列都设原偏置对照。"
              "额外的偏置校准只利用 157 张开发图中的负例，把检测分已经触发的误报计入预算，再给分类头分配余额。"
              "虽然概率阈值仍为 0.5，改变盆栽偏置等效于移动分类分支的 logit 决策边界。",
              "",f"共评分 {len(ranked)} 个配置。12 个未作开发集偏置校准的池化后编辑直接复用了首次实验逐图结果，属于重复对照。"
              "补充实验重新计算了原模型和池化前编辑候选的三头输出，并在相同批次的特征上评价偏置设置。",
              "","## 各方案对照","",
              "| 编辑位置 | 偏置 | 合格 / 已评分 | 该组排序首位 | 小盆栽命中 | TP / FP / FN |",
              "|---|---|---:|---|---:|---:|"]
    for fam,lab in LABELS.items():
        for kind,bias in BIAS.items():
            group=[c for c in ranked if c["family"]==fam and c["kind"]==kind]
            if not group:
                lines.append(f"| {lab} | {bias} | 0 / 0 | 无可评分设置 | — | — |")
                continue
            c=group[0]; p=c["plant"]
            lines.append(f"| {lab} | {bias} | {sum(g['eligible'] for g in group)} / {len(group)} | `{c['name']}` | {p['small_tp']}/6 | {p['tp']} / {p['fp']} / {p['fn']} |")
    if best:
        original=[c for c in ranked if c["direction"]==best["direction"] and c["kind"]=="original_bias"][0]
        if best["kind"]=="dev_negative_bias":
            lines += ["",f"锁定方案在校准前命中 {original['plant']['small_tp']}/6、误报 {original['plant']['fp']} 张。"
                      +("该权重方向在本开发集上依赖偏置校准才达标。" if not original["eligible"] else "同一方向在原偏置下也达标。")]
        else:
            lines += ["","锁定方案沿用原方案偏置即可达标。"]
    lines += ["","## 全部候选按选参规则排序","",
              "先筛合格方案，再按小盆栽命中更多、误报更少、盆栽总命中更多、权重改动范数更小和候选名称依次排序。下表后半部分也按相同次序列出未达标方案，以便检查得失。","",
              "| 序 | 候选 | 小盆栽 | TP / FP / FN | 盆栽 F1 | 宏 F1 | 新增 / 消除误报 | 新增 / 丢失小目标 | 达标 |","|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for i,c in enumerate(ranked,1):
        p,r=c["plant"],c["relative"]
        lines.append(f"| {i} | `{c['name']}` | {p['small_tp']}/6 | {p['tp']} / {p['fp']} / {p['fn']} | {p['f1']:.4f} | {c['tasks']['macro_f1']:.4f} | {len(r['new_fp'])} / {len(r['removed_fp'])} | {len(r['gained_small'])} / {len(r['lost_small'])} | {'是' if c['eligible'] else '否'} |")
    for skip in sel["skipped_bias"]:
        lines += ["",f"`{skip['name']}` 的检测分支已产生 {skip['detection_only_fp']} 张误报，超过 4 张预算，无法仅靠分类偏置满足约束。"]
    lines+=["","## 最终复核",""]
    if best:
        for title,base,edit,changes in (("开发集",ref,sel["verified_development"],best["relative"]),
                                        ("复用留出集",fin["hold"]["baseline"],fin["hold"]["selected"],fin["hold"]["relative"])):
            lines += [f"### {title}","","| 方案 | 小盆栽 | TP / FP / FN | 盆栽 F1 | 宏 F1 | mAP50 | mIoU |","|---|---:|---:|---:|---:|---:|---:|",task_rows("原模型＋检测辅助",base),task_rows("锁定方案＋检测辅助",edit),""]
            for k,desc in (("gained_small","新增小盆栽命中"),("lost_small","丢失小盆栽命中"),("new_fp","新增误报"),("removed_fp","消除误报")):
                lines.append(desc+"为 "+("、".join(f"[{iid}](../../VOCdataset/trainval/trainval_images/{iid}.jpg)" for iid in changes[k]) or "0 张")+"。")
            lines.append("")
        cp=fin["checkpoint"]
        lines += [f"已按云端摘要重建并逐张量核对[完整检查点](output/{cp['name']})。SHA-256 为 `{cp['sha256']}`。",
                  "", "开发集参与偏置校准和方案选择。158 张留出图仅在本次选定后运行，这批图片已用于既往实验，不能视为全新的盲测集。"]
    else:
        lines += ["本次无候选进入留出前向推理，没有生成选中检查点。"]
    lines += ["", "[首次实验与特征诊断](../实验报告.md) · [逐图结果及选参明细](output/selection.json) · [最终汇总](output/final.json) · [云端日志](cloud.log) · [运行入口](extra4.py) · [池化前编辑程序](spatial4.py)"]
    return "\n".join(lines)+"\n"


def main():
    archive=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"extra_retrieved.zip"
    check((DEST/"实验报告.md").is_file(), "deliver first round before supplement")
    with tempfile.TemporaryDirectory(dir=COURSE,prefix="round4_extra_verify_") as t:
        stage=Path(t)/"delivery"; stage.mkdir()
        extract(archive,stage)
        info=verify(stage)
        (stage/"本轮结论.md").write_text(render(*info),encoding="utf-8")
        if TARGET.exists():
            for src in stage.rglob("*"):
                if src.is_file():
                    dst=TARGET/src.relative_to(stage)
                    check(dst.is_file() and file_hash(src)==file_hash(dst),"existing file differs "+str(dst))
        else:
            stage.rename(TARGET)
    print(TARGET/"本轮结论.md")


if __name__=="__main__":
    main()
