"""Re-evaluate frozen references under the same CUDA backend as the trained heads."""
import json
import time

import torch

import experiment as job


if __name__ == "__main__":
    while not (job.OUTPUT / "training.csv").exists():
        time.sleep(5)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, _ = job.load_model(job.ARCHIVE, job.DEVICE)
    _, val_ids = job.split_ids(job.DATASET)
    splits = json.loads(job.DEV_PARTITION.read_text(encoding="utf-8"))
    dev, hold = (set(splits[k]) for k in ("dev_ids", "hold_ids"))
    groups = {"development": [i for i, sid in enumerate(val_ids) if sid in dev],
              "verification": [i for i, sid in enumerate(val_ids) if sid in hold], "all": range(315)}
    data = {size: job.VOCMultiTask(str(job.DATASET), val_ids, train=False, canvas=size, with_original=True)
            for size in (512, 640)}
    truth = job.val_truth(data[512])
    rows = []
    for size, dataset in data.items():
        records, _ = job.collect(model, dataset, {"base": job.BASE}, name=f"matched FP32 base{size}")
        for group, indices in groups.items():
            for mode, value in job.score(records["base"], truth, indices).items():
                rows.append({"recipe": f"base{size}", "group": group, "mode": mode,
                             **{k: value[k] for k in (*job.SCORES, "mAP75")}})
        del records
    job.csv_file(job.OUTPUT / "matched_fp32_baselines.csv", rows)
    print("Matched-backend references saved", flush=True)
