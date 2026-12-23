import zipfile
from evaluation import NAMES
from run_combo3 import export_image


def export_predictions(folder, predictions, ids):
    for subfolder in ("classification","detection","segmentation"):
        (folder/subfolder).mkdir(parents=True,exist_ok=True)
    omitted=0
    for image_id,record in zip(ids,predictions,strict=True):
        omitted+=export_image(folder,image_id,record["mask"].shape,record)
    for i,category in enumerate(NAMES):
        labels="".join(f"{sid}  1\n" if row["class_present"][i] else f"{sid} -1\n"
                       for sid,row in zip(ids,predictions,strict=True))
        (folder / "classification" / f"{category}_predictions.txt").write_text(labels,encoding="utf-8",newline="\n")
    return omitted


def save_package(folder):
    temporary=folder.parent/"predictions.pending.zip"
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path,path.relative_to(folder.parent).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        image_count=len(list((folder/"segmentation").glob("*.png")))
        assert archive.testzip() is None and len(archive.namelist())==20+2*image_count
    temporary.replace(folder.parent/"predictions.zip")
