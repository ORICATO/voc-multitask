"""Generate a small, explainable shortlist from the saved 315-image screening data."""
import json

from evaluation import CACHE, OUT, save_json, save_csv


def read(name, size):
    return json.loads((CACHE/f"{name}_{size}.json").read_text(encoding="utf-8"))


def candidate(size, mode):
    if mode == "shared":
        rows = read("local_options", size)
        choices = [r for r in rows if r["penalty"] is None]
        cls = max(choices, key=lambda r: (r["oof"], r["calibrated_all"]))
        cls_score = cls["calibrated_all"]
        common = {"rules":[cls["rule"]], "choice":[0]*20, "thresholds":cls["all_thresholds"]}
        assert len(set(common["thresholds"]))==1
        method = "simple"
        fit = "none"
    else:
        rows = read("routed",size)
        choices = [r for r in rows if r["fit"]==mode]
        cls = max(choices, key=lambda r: (r["all"],r["oof"], r["regularization"]))
        cls_score = cls["all"]
        common = cls["policy"]
        method = fit = mode
    r = read("box_alignment",size)
    choices = [k for k in r["options"] if k["scheme"]==method and k["scaling"] in ("shared",method)]
    det = max(choices,key=lambda x:(x["all"],x["ap75"]))
    plans = r["plans"][method]
    estimates = read("seg_final",size)
    correction = max((x for x in estimates["bias_options"] if x["fit"]==fit),key=lambda x:x["all"])
    seg = estimates["config"].copy()
    segment = {k:v for k,v in seg.items() if k not in ("dev","hold","all")}
    segmentation = {**segment,"bias":correction["bias"]}
    detector = {**plans, "scales":det["scales"]}
    metadata = {"macro_f1":cls_score, "mAP50":det["all"], "mIoU":correction["all"],
                "mean":(cls_score+det["all"]+correction["all"])/3,
                "classification_threshold_refit_oof":cls["oof"],"ap75":det["ap75"],
                "small":det["all_small"], "num_detector_policies":len(set(detector["choice"]))}
    return {"size":size,"calibration":mode,"classification":common,"detection":detector,
            "segmentation":segmentation}, metadata


def main():
    plans={}
    report=[]
    for size in (480,512,544,576,608):
        for mode in ("shared","dev","all"):
            name=f"{mode}_{size}"
            plans[name],scores=candidate(size,mode)
            report.append({"name":name,**scores})
    save_json(OUT/"validation_candidates.json",plans)
    save_csv(OUT/"assembled_estimates.csv",report)
    for row in sorted(report,key=lambda r:-r["mean"]):
        print(row["name"], *(round(row[k],6) for k in ("macro_f1","mAP50","mIoU","mean")),
              "small",row["small"],"det policies",row["num_detector_policies"])


if __name__=="__main__":
    main()
