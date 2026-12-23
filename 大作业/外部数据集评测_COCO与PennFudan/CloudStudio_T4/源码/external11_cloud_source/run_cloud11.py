"""Run both frozen external benchmarks from an isolated Cloud Studio working directory."""
import csv
import hashlib
import importlib
import inspect
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
BASE_SIZE = 360989371
BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
SESS = Path("/workspace/voc_epoch21_verify_20261204")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit(name,payload):
    (HERE/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")


def checkpoint():
    paths = [Path(os.environ.get("EXT11_BASE","/nonexistent")), SESS/"best_epoch21_model.pth"]
    root = Path("/workspace")
    for path in paths:
        if path.is_file() and sha(path)==BASE_SHA:
            return path
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {"node_modules",".cache",".git","val2017","site-packages","trainval_images","__pycache__","PNGImages","PedMasks",".venv"}]
        for name in names:
            if name.endswith((".pth",".pt")):
                p=Path(folder)/name
                if p.stat().st_size==BASE_SIZE and sha(p)==BASE_SHA:
                    return p
    raise FileNotFoundError("Epoch 21 checkpoint with SHA256 "+BASE_SHA+" was not found under /workspace")


def dependency():
    sys.path.insert(0,str(HERE/"vendor"))
    try:
        from pycocotools import mask
        return "preinstalled"
    except (ModuleNotFoundError, ImportError, ValueError):
        pass
    vendor=HERE/"vendor"
    vendor.mkdir(exist_ok=True)
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    usable=set(sys_tags())
    for name,url,digest in json.loads((HERE/"wheels.json").read_bytes()):
        if not (parse_wheel_filename(name)[-1] & usable):
            continue
        wheel=HERE/name
        sources=[url, url.replace("https://files.pythonhosted.org/packages/","https://pypi.tuna.tsinghua.edu.cn/packages/")]
        for address in sources:
            try:
                with urllib.request.urlopen(address,timeout=12) as stream:
                    wheel.write_bytes(stream.read())
                if sha(wheel)!=digest:
                    raise ValueError("wheel checksum failed")
                with zipfile.ZipFile(wheel) as archive:
                    assert archive.testzip() is None
                    archive.extractall(vendor)
                importlib.invalidate_caches()
                from pycocotools import mask
                return "verified-wheel "+name
            except Exception as error:
                print("wheel fallback",address,repr(error),flush=True)
    for index in ("https://pypi.tuna.tsinghua.edu.cn/simple","https://mirrors.cloud.tencent.com/pypi/simple","https://pypi.org/simple"):
        status=subprocess.run([sys.executable,"-m","pip","install","--no-deps","--retries","1","--timeout","15","--target",str(vendor),"--upgrade","--index-url",index,"pycocotools==2.0.11"])
        if status.returncode==0:
            importlib.invalidate_caches()
            from pycocotools import mask
            return "pip "+index
    raise RuntimeError("All pycocotools sources failed")


def verify_screen(name,files,dest):
    old=json.loads((REFERENCE/(name+"_overlap.json")).read_bytes())
    result=dest/"dedup"
    result.mkdir(parents=True,exist_ok=True)
    content="".join("%d %s\n"%(i,sha(path)) for i,path in files).encode()
    assert len(files)==old["n_kept"]==old["external_original"] and old["n_excluded"]==0 and old["course_images"]==2273
    assert hashlib.sha256(content).hexdigest()==old["image_manifest_sha256"]
    (result/"external_images_sha256.txt").write_bytes(content)
    (result/"excluded_ids.txt").write_bytes(b"")
    shutil.copyfile(REFERENCE/(name+"_overlap.json"),result/"overlap.json")
    print("CLOUD_CHECKED_EXTERNAL_FILE_HASHES",name,len(files),old["image_manifest_sha256"],flush=True)


def outputs():
    specs={}
    for section in ("coco","penn"):
        folder=HERE/section
        p=folder/"predictions.jsonl"
        report=json.loads((folder/"scores.json").read_bytes())
        assert sha(p)==(report.get("predictions_sha256") or report["prediction_sha256"])
        assert (report.get("count") or report.get("images_tested"))=={"coco":5000,"penn":170}[section]
        specs[section]={"predictions_sha256":sha(p),"scores_sha256":sha(folder/"scores.json"),"scores":report["scores"]}
    emit("completion.json",{"finished_utc":time.strftime("%FT%TZ",time.gmtime()),"cloud_run":str(HERE),"datasets":specs})
    for fn,full in [("external11_cloud_brief.zip",False),("external11_cloud_full.zip",True)]:
        with zipfile.ZipFile(HERE/fn,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for name in ["completion.json","environment.json","cloud.log","data/data_integrity.json"]:
                z.write(HERE/name,name)
            for section in ("coco","penn"):
                p=HERE/section
                for file in sorted(p.rglob("*")):
                    if not file.is_file() or "batches" in file.parts:
                        continue
                    if full or file.name not in ("predictions.jsonl","external_images_sha256.txt"):
                        z.write(file,file.relative_to(HERE))
    print("CLOUD_EXTERNAL11_DONE",str(HERE/"external11_cloud_full.zip"),str(HERE/"external11_cloud_brief.zip"),flush=True)


def main():
    os.chdir(HERE)
    base=checkpoint()
    vendors=[SESS/"baseline_deps",SESS/"_train/vendor",base.parent/"baseline_deps",base.parent/"_train/vendor"]
    env=dict(os.environ,EXT11_COURSE=str(HERE/"course"),EXT11_RULES=str(HERE/"rules"),EXT11_BASE=str(base),
             EXT11_PROTOCOL=str(REFERENCE/"scale8_protocol.json"),EXT11_VENDOR=str(vendors[0]))
    extra=[str(p) for p in [HERE/"vendor",*vendors] if p.is_dir()]
    for path in extra:
        if path not in sys.path:
            sys.path.append(path)
    env["PYTHONPATH"]=os.pathsep.join([str(HERE/"vendor"),*extra,env.get("PYTHONPATH","")])
    os.environ.update(env)
    import torch,timm
    assert torch.cuda.is_available()
    dependency_method=dependency()
    info=dict(started_utc=time.strftime("%FT%TZ",time.gmtime()),hostname=platform.node(),cwd=str(HERE),python=sys.version,torch=str(torch.__version__),
        timm=str(timm.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,base_path=str(base),
        base_sha256=sha(base),pycocotools=dependency_method,torch_load_weights_only="weights_only" in inspect.signature(torch.load).parameters,
        python_has_zip_strict=sys.version_info>=(3,10),int_bit_count_supported=hasattr(int,"bit_count"),python_executable=sys.executable)
    emit("environment.json",info)
    print("CLOUD_EXTERNAL11_ENV",json.dumps(info),flush=True)
    from fetch_cloud11 import prepare
    data=HERE/"data"
    # Two independent downloads; start Penn GPU as soon as its smaller archive is verified.
    from concurrent.futures import ThreadPoolExecutor
    import threading
    def fetch(dataset):
        # Fetch modules use a shared report; both run sequentially to preserve complete source provenance.
        return prepare(data,dataset=dataset)
    fetch("penn")
    p_out=HERE/"penn"
    files=list(enumerate(sorted((data/"PennFudanPed/PNGImages").glob("*.png")),1))
    verify_screen("penn",files,p_out)
    with ThreadPoolExecutor(max_workers=1) as pool:
        coco_download=pool.submit(fetch,"coco")
        sys.path.insert(0,str(HERE/"penn_code"))
        import evaluate_penn
        evaluate_penn.evaluate(data/"PennFudanPed",p_out,2)
        coco_download.result()
    folder=HERE/"coco"
    files=sorted([(int(p.stem),p) for p in (data/"val2017").glob("*.jpg")])
    verify_screen("coco",files,folder)
    subprocess.run([sys.executable,"-u",str(HERE/"evaluate11.py"),"--images",str(data/"val2017"),
        "--annotations",str(data/"instances_val2017.json"),"--out",str(folder),"--exclude",str(folder/"dedup/excluded_ids.txt")],check=True)
    outputs()


if __name__=="__main__":
    main()
