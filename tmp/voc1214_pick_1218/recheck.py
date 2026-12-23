import os, io, base64, zipfile, shutil
os.environ.setdefault("OMP_NUM_THREADS","4")
from select_cases import HERE, MODEL, read_csv, read, save, sha, NAMES, np, Image, Path
from predict import Predictor
import torch
torch.set_num_threads(4)
model=Predictor()
ids="2011_003019 2010_003010 2010_005876 2008_003333 2010_000503 2008_003379 2011_001159 2010_001131 2009_004987".split()
pool={row["id"]:row for row in read(HERE/"pool.json")}
print(model.device,torch.__version__,model.side,model.pol["threshold"],flush=True)
checked=[]
for sid in ids:
    row=pool[sid]
    folder=MODEL/row["split"]
    prob=read_csv(folder/"class_probabilities.csv")[sid]
    dest=Path(r"大作业\VOCdataset")
    f=Path(row["file"])
    twin=dest/f.parent.parent.name/f.parent.name/f.name
    same=twin.is_file() and sha(twin)==sha(f)
    r=model.predict(f)
    with zipfile.ZipFile(folder/"predictions.zip") as z:
        png=z.read(f"predictions/segmentation/{sid}.png")
    mask=np.array(Image.open(io.BytesIO(png)))
    raw=np.asarray(r["det"])
    above=raw[raw[:,5]>=.50]
    diff=int((r["mask"]!=mask).sum())
    pm=float(np.abs(r["prob"]-np.array([float(prob[n]) for n in NAMES])).max())
    bm=float(np.abs(above-row["bb"]).max()) if len(above)==len(row["bb"]) else -1
    print(sid,"original:",same,"class max diff",pm,"det max diff",bm,"pixel diff",diff,flush=True)
    assert [n for n,yes in zip(NAMES,r["present"]) if yes]==row["cls"]
    assert diff==0 and pm<1e-5 and 0<=bm<1e-5
    row["source"]=str(twin) if same else str(f)
    row["sha256"]=sha(f)
    row["labels"]=NAMES
    (HERE/(sid+".bin")).write_bytes(mask.tobytes())
    checked.append(row)
save(HERE/"checked.json",checked)
