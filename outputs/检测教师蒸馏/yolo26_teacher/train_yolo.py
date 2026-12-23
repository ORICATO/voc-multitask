"""Fit the YOLO26l VOC teacher and lock its duration on a training-only pilot."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET


VERSION = "8.4.30"
ASSET = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt"
WEIGHT_SHA = "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"
SPLIT_SHA = "c791f00bf70381547dffbe9512a7759343c1e8ee283dfcbdec303b9dedb4c35d"
NAMES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
PREDICT = dict(imgsz=832, conf=.05, iou=.60, max_det=100, end2end=False, rect=False, half=False,
               agnostic_nms=False, augment=False)


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def copy_atomic(source, dest, link=False):
    temp = dest.with_suffix(".pt.tmp")
    temp.unlink(missing_ok=True)
    if link:
        try:
            os.link(source, temp)
        except OSError:
            shutil.copyfile(source, temp)
    else:
        shutil.copyfile(source, temp)
    temp.replace(dest)


def datasets(args):
    import yaml
    split = json.loads(args.split.read_bytes())
    if sha(args.split) != SPLIT_SHA:
        raise ValueError("Unexpected archived 1058/200 + 1258/315 split")
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if set(cfg) - {"path", "train", "val", "nc", "names"} or cfg["names"] != NAMES or cfg["nc"] != 20:
        raise ValueError("Use the course YOLO detection YAML with the fixed 20-class order")
    root = Path(cfg["path"]).resolve(strict=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["split_sha256"] != SPLIT_SHA:
        raise ValueError("Prepared dataset split differs")
    groups = {"train": "teacher_train" if args.stage == "pilot" else "train", "val": "teacher_dev"}
    refs, digests = {}, {}
    for key, group in groups.items():
        path = root / cfg[key]
        entries = [Path(p) for p in path.read_text(encoding="utf-8-sig").splitlines()]
        if [p.stem for p in entries] != split[group] or any(not p.is_absolute() for p in entries):
            raise ValueError(f"{key} list differs from the archived {group} IDs")
        refs[key] = entries
        digests[key] = sha(path)
    return refs, Path(manifest["dataset"]), dict(data_sha256=sha(args.data), list_sha256=digests,
                                                manifest_sha256=sha(manifest_path), split_sha256=SPLIT_SHA)


def course_metric(path):
    if path is None:
        import metrics
        return metrics.detection_map, sha(metrics.__file__)
    spec = importlib.util.spec_from_file_location("course_yolo_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.detection_map, sha(path)


def truths(raw, entries):
    import numpy as np
    rows = []
    for entry in entries:
        ann = ET.parse(raw / "trainval/trainval_annotations" / (entry.stem + ".xml"))
        boxes, labels = [], []
        for obj in ann.findall("object"):
            coords = [int(obj.findtext("bndbox/" + k)) for k in ("xmin","ymin","xmax","ymax")]
            boxes.append([coords[0]-1,coords[1]-1,coords[2],coords[3]])
            labels.append(NAMES.index(obj.findtext("name")) + 1)
        rows.append(dict(boxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4), labels=np.asarray(labels)))
    return rows


def pilot_eval(ema, entries, targets, metric, batch_size, deadline):
    import cv2
    import numpy as np
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops

    size = PREDICT["imgsz"]
    resize = LetterBox((size,size),auto=False,stride=int(ema.stride.max()))
    device = next(ema.parameters()).device
    old_mode, old_training = ema.end2end, ema.training
    if not old_mode or not all(p.dtype == torch.float32 for p in ema.parameters()):
        raise ValueError("Expected the FP32 dual-head EMA produced by the YOLO26 trainer")
    predictions = []
    try:
        ema.eval()
        ema.end2end = False
        with torch.inference_mode():
            for start in range(0,len(entries),batch_size):
                check_deadline(deadline)
                frames = [cv2.imread(str(path)) for path in entries[start:start+batch_size]]
                if any(f is None for f in frames):
                    raise OSError("Unreadable pilot validation image")
                # BasePredictor.pre_transform(rect=False) and BGR->RGB with FP32 /255.
                array = np.stack([resize(image=frame) for frame in frames])[...,::-1].transpose(0,3,1,2)
                images = torch.from_numpy(np.ascontiguousarray(array)).to(device).float().div_(255)
                output = ema(images)
                detections = nms.non_max_suppression(output,PREDICT["conf"],PREDICT["iou"],
                                                      agnostic=False,max_det=PREDICT["max_det"],nc=20,
                                                      end2end=False)
                for frame, det in zip(frames,detections,strict=True):
                    boxes = ops.scale_boxes(images.shape[2:],det[:,:4].clone(),frame.shape[:2])
                    predictions.append(dict(boxes=boxes.cpu().numpy(), labels=det[:,5].long().cpu().numpy()+1,
                                            scores=det[:,4].cpu().numpy()))
    finally:
        ema.end2end = old_mode
        ema.train(old_training)
    ap, per_class = metric(predictions,targets)
    ap = float(ap)
    if not math.isfinite(ap) or not 0 <= ap <= 1 or len(per_class) != 20:
        raise ValueError("Invalid all-points course AP50")
    return dict(map50=100*ap, per_class_ap50=[100*float(v) for v in per_class], images=len(entries))


class Deadline(Exception):
    pass


def check_deadline(limit):
    if limit is not None and time.time() >= limit:
        raise Deadline()


def run(args):
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionTrainer
    if ultralytics.__version__ != VERSION:
        raise ValueError(f"Expected ultralytics=={VERSION}, found {ultralytics.__version__}")
    if args.weights.stat().st_size != 53211173 or sha(args.weights) != WEIGHT_SHA:
        raise ValueError(f"Expected official unmodified YOLO26l asset {ASSET} (SHA-256 {WEIGHT_SHA})")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("The selected CUDA device is unavailable")
    refs, raw, data_proof = datasets(args)
    metric, metric_sha = course_metric(args.metrics_py)
    cap = args.pilot_cap or args.epochs
    shared = dict(model="YOLO26l",ultralytics=VERSION,weights_sha256=WEIGHT_SHA,weights_url=ASSET,
                  epochs_horizon=args.epochs,pilot_cap=cap,close_mosaic=args.epochs-cap+min(5,cap//4),
                  imgsz=832,batch=args.batch,workers=args.workers,seed=42,amp=args.device!="cpu",
                  optimizer="auto",cos_lr=False,device=args.device,course_metric_sha256=metric_sha,
                  script_sha256=sha(__file__),pilot_predict=PREDICT)
    run_dir = args.out.resolve() / args.stage
    run_dir.mkdir(parents=True,exist_ok=True)
    report_file = run_dir / "report.json"
    target, pilot_proof = cap, None
    if args.stage == "full":
        pilot = json.loads((args.out / "pilot/report.json").read_bytes())
        if (pilot["status"] != "complete" or pilot["completed_epochs"] != cap or
                pilot["config"]["shared"] != shared or pilot["config"]["data"]["split_sha256"] != SPLIT_SHA or
                pilot["config"]["data"]["manifest_sha256"] != data_proof["manifest_sha256"]):
            raise ValueError("Full refit requires a completed pilot with the matching fixed schedule and inputs")
        best = max(pilot["history"],key=lambda row:(row["dev"]["map50"],-row["epoch"]))
        target = best["epoch"]
        if target != pilot["selected_epoch"] or sha(args.out / "pilot/selected.pt") != pilot["selected_sha256"]:
            raise ValueError("Pilot selected checkpoint does not match the recorded AP50 winner")
        pilot_proof = dict(selected_epoch=target,selected_sha256=pilot["selected_sha256"],
                           selected_map50=best["dev"]["map50"])
    config = dict(stage=args.stage,shared=shared,data=data_proof,train_images=len(refs["train"]),
                  validation_images=len(refs["val"]) if args.stage=="pilot" else 0,
                  selected_on="teacher_dev" if args.stage=="pilot" else "locked_pilot_epoch",
                  pilot=pilot_proof)
    if report_file.exists():
        report = json.loads(report_file.read_bytes())
        if report["config"] != config:
            raise ValueError("Saved configuration differs from this invocation")
    else:
        report = dict(config=config,history=[],completed_epochs=0,selected_epoch=None,
                      selected_sha256=None,status="ready",target_epoch=target)
        write_json(report_file,report)
    weights = run_dir / "checkpoints"
    weights.mkdir(exist_ok=True)
    def saved(epoch):
        return weights / f"epoch{epoch}.pt"
    def publish_selection():
        if report["selected_epoch"] is None:
            return
        source, dest = saved(report["selected_epoch"]), run_dir/"selected.pt"
        if not dest.is_file() or sha(dest) != report["selected_sha256"]:
            if sha(source) != report["selected_sha256"]:
                raise ValueError("Invalid persisted selected epoch checkpoint")
            copy_atomic(source,dest,link=True)

    previous = report["completed_epochs"]
    if previous != len(report["history"]) or (previous and sha(saved(previous)) != report["last_sha256"]):
        raise ValueError("Incomplete last committed epoch")
    publish_selection()
    stop = min(target,args.stop_after or target)
    if previous >= stop:
        return report
    targets = truths(raw,refs["val"]) if args.stage=="pilot" else None
    epoch_started = train_seconds = 0.
    current_dev = None

    class CourseTrainer(DetectionTrainer):
        def validate(self):
            nonlocal current_dev
            if args.stage=="full":
                # Upstream also calls validate at the final epoch when val=False.
                return {},0.
            current_dev = pilot_eval(self.ema.ema,refs["val"],targets,metric,args.batch,args.deadline_unix)
            score = current_dev["map50"]/100
            if self.best_fitness is None or score > self.best_fitness:
                self.best_fitness = score
            return {"metrics/course_mAP50":score},score

        def final_eval(self):
            # Upstream otherwise runs another validation and strips optimizer state.
            pass

    model_path = saved(previous) if previous else args.weights.resolve()
    overrides = dict(model=str(model_path),data=str(args.data.resolve()),project=str(run_dir),
                     name="ultralytics",exist_ok=True,task="detect",epochs=args.epochs,
                     close_mosaic=shared["close_mosaic"],batch=args.batch,workers=args.workers,
                     seed=42,imgsz=832,optimizer="auto",device=args.device,amp=shared["amp"],cos_lr=False,
                     rect=False,cache=False,patience=0,deterministic=True,plots=False,save=True,save_period=-1,
                     val=args.stage=="pilot",resume=str(model_path) if previous else False,
                     conf=PREDICT["conf"],iou=PREDICT["iou"],max_det=PREDICT["max_det"])
    trainer = CourseTrainer(overrides=overrides)

    def setup(t):
        head = t.model.model[-1]
        if (t.start_epoch != previous or not t.model.end2end or not hasattr(head,"one2one_cv3")
                or head.reg_max != 1 or head.nc != 20 or t.batch_size != args.batch
                or t.data["names"] != dict(enumerate(NAMES))):
            raise ValueError("Unexpected resume epoch, detection architecture, batch or class order")
        for loader,key in ((t.train_loader,"train"),(t.test_loader,"val")):
            paths = [Path(x).stem for x in loader.dataset.im_files]
            if len(paths) != len(refs[key]) or set(paths) != {p.stem for p in refs[key]}:
                raise ValueError(f"Trainer {key} dataloader differs from its fixed split")
        report["runtime"] = dict(ultralytics=ultralytics.__version__,torch=str(torch.__version__),
                                 device=str(t.device),gpu=torch.cuda.get_device_name(t.device) if t.device.type=="cuda" else None,
                                 optimizer=type(t.optimizer).__name__,resolved_amp=bool(t.amp),
                                 dual_head=True,reg_max=head.reg_max,classes=head.nc)
        write_json(report_file,report)

    def begin(t):
        nonlocal epoch_started,current_dev
        check_deadline(args.deadline_unix)
        current_dev = None
        epoch_started = time.monotonic()

    def trained(t):
        nonlocal train_seconds
        if t.device.type=="cuda":
            torch.cuda.synchronize(t.device)
        train_seconds = time.monotonic()-epoch_started

    def commit(t):
        epoch=t.epoch+1
        if epoch != report["completed_epochs"]+1 or t.batch_size != args.batch:
            raise ValueError("Unexpected epoch order or automatic batch change")
        if args.stage=="pilot" and (current_dev is None or current_dev["images"]!=len(refs["val"])):
            raise ValueError("Pilot epoch is missing its fixed validation result")
        previous_best=report["selected_epoch"]
        row=dict(epoch=epoch,train_seconds=train_seconds,epoch_seconds=time.monotonic()-epoch_started,
                 lrs={k:float(v) for k,v in t.lr.items()},
                 losses={k:float(v) for k,v in t.label_loss_items(t.tloss).items()})
        if current_dev is not None:
            row["dev"]=current_dev
        copy_atomic(t.last,saved(epoch))
        digest=sha(saved(epoch))
        report["history"].append(row)
        if args.stage=="pilot":
            chosen=max(report["history"],key=lambda r:(r["dev"]["map50"],-r["epoch"]))["epoch"]
        else:
            chosen=epoch if epoch==target else None
        if chosen==epoch:
            report.update(selected_epoch=epoch,selected_sha256=digest)
        report.update(completed_epochs=epoch,last_sha256=digest,last_file=str(saved(epoch)),
                      status="complete" if epoch==target else "in_progress")
        write_json(report_file,report)
        if chosen==epoch:
            copy_atomic(saved(epoch),run_dir/"selected.pt",link=True)
        # Delete only older files produced by this stage after the atomic receipt is durable.
        for old in {epoch-1,previous_best} - {None,0,report["selected_epoch"],epoch}:
            saved(old).unlink(missing_ok=True)
        print("YOLO_EPOCH",args.stage,json.dumps(row),flush=True)
        t.stop |= epoch>=stop or (args.deadline_unix is not None and
                                  time.time()+1.1*row["epoch_seconds"]>=args.deadline_unix)

    trainer.add_callback("on_pretrain_routine_end",setup)
    trainer.add_callback("on_train_epoch_start",begin)
    trainer.add_callback("on_train_batch_end",lambda t:check_deadline(args.deadline_unix))
    trainer.add_callback("on_train_epoch_end",trained)
    trainer.add_callback("on_model_save",commit)
    try:
        check_deadline(args.deadline_unix)
        trainer.train()
    except Deadline:
        print("YOLO_DEADLINE rolled back to the last completed epoch",flush=True)
    if report["completed_epochs"]<target:
        report["status"]="paused"
        write_json(report_file,report)
    publish_selection()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["pilot","full"],required=True)
    for name in ("data","split","weights","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--epochs",type=int,required=True,help="Common LR horizon for both stages")
    parser.add_argument("--pilot-cap",type=int,help="Lock the pilot selection grid to epochs 1..E (default horizon)")
    parser.add_argument("--stop-after",type=int,help="Pause this invocation after an absolute epoch")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--device",default="0")
    parser.add_argument("--metrics-py",type=Path,help="Course metrics.py containing detection_map")
    parser.add_argument("--deadline-unix",type=float,help="UTC Unix time, monitored at batch boundaries")
    args=parser.parse_args()
    if (args.epochs<1 or not 1<=(args.pilot_cap if args.pilot_cap is not None else args.epochs)<=args.epochs
            or args.workers<0 or args.batch<1 or (args.stop_after is not None and args.stop_after<1)
            or (args.device!="cpu" and not args.device.isdecimal())):
        parser.error("Invalid epoch, batch, worker or single-device setting")
    report=run(args)
    print("YOLO_STAGE",args.stage,report["status"],report["completed_epochs"],
          report["selected_epoch"],report["selected_sha256"],flush=True)


if __name__=="__main__":
    main()
