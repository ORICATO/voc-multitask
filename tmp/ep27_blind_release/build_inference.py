"""Bundle only functions used at inference, excluding all labeled dataset and score entry points."""
import ast
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[2] / "outputs"
src = root / "combo3_ep27_验证集优化" / "源码"
dest = root / "combo3_ep27_验证选模与最终预测" / "源码"
dest.mkdir(exist_ok=True)

def extract(name, symbols):
    original = (src / (name+".py")).read_text(encoding="utf-8")
    tree = ast.parse(original)
    desired = set(symbols.split())
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in desired:
            nodes.append(node)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in desired:
            nodes.append(node)
    used = {n.id for node in nodes for n in ast.walk(node) if isinstance(n,ast.Name)}
    imports = []
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            node.names = [n for n in node.names if (n.asname or n.name.split(".")[0]) in used]
            if node.names:
                imports.append(ast.unparse(node))
    lines = original.splitlines()
    segments = []
    for n in nodes:
        first = min([n.lineno]+[d.lineno for d in getattr(n,"decorator_list",[])])
        segments.append("\n".join(lines[first-1:n.end_lineno]))
    body = "\n".join(imports)+"\n\n\n"+"\n\n\n".join(segments)+"\n"
    if name=="run_combo3":
        body = "\n".join(line for line in body.splitlines() if not line.startswith(("        reference =", "        published =")))
        body = body.replace("return model.eval().to(device), published", "return model.eval().to(device), None")
    compile(body,name,"exec")
    (dest/(name+".py")).write_text(body,encoding="utf-8")

symbols = {
    "evaluation":"OUT WEIGHT NAMES overlaps save_json",
    "cache_raw":"setup geo_from extract",
    "suppression":"select_boxes",
    "fusion":"pool_at decode mask_ratio class_features classify original_joint_scores",
    "det_screen":"combine box_options apply_detection",
    "components":"regions component_info integrate",
    "class_policy":"routed_score",
    "class_fusion":"fuse",
    "local_screen":"local_score",
    "local_evidence":"local_evidence",
    "quality":"concentrations vote_fields extract_quality load_models add_models",
    "refine_seg":"penalties",
    "semantic_prior":"build_prior",
    "logit_calibration":"segment_logits",
    "small_recovery":"build_pool recover",
    "spatial_evidence":"cam_logits spatial_map change_logits",
    "align_boxes":"aligned decode_variants",
    "branch_search":"render_detections blend_detections",
    "run_combo3":"SHA256 CHECKPOINT load_model xml_box export_image",
    "deliver":"export_predictions save_package",
    "voc_kd_inputs/data":"MEAN STD",
}
for file in ("inference.py","predict_one.py","export_locked.py","requirements.txt","candidates.py",
             "voc_kd_inputs/__init__.py","voc_kd_inputs/overall_rules.py","voc_kd_inputs/model.py","voc_kd_inputs/backbone.py"):
    (dest/file).parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src/file,dest/file)
heads=dest/"voc_kd_inputs"/"voc_heads"
heads.mkdir(exist_ok=True)
for path in (src/"voc_kd_inputs"/"voc_heads").glob("*.py"):
    shutil.copyfile(path,heads/path.name)
for module, names in symbols.items():
    extract(module,names)
for path in dest.rglob("*.py"):
    text=path.read_text(encoding="utf-8")
    assert not any(term in text for term in ("read_test_truth","VOC700","SegmentationClass/","Annotations/","test_selected.csv","def evaluate(","def summarize(")),path
print("Inference modules packaged and scanned:",len(list(dest.rglob("*.py"))))
