"""Assemble verified epoch-21 substates on CPU, with a bit-exact portable winner patch."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


BASE_SHA = "0dbfb7d8e8b4c3429c277a6f9b188a6eadf90088960a8b02615d38bdfc2da54f"
HIST_SHA = "1dc6c9b07a2784fcdf3f0bc6e7292ef8e107f06bf06ad711bd3534408cd36ed8"
RULE = {"cls":"box_and_mask", "det":"box_mask", "seg":"image_and_box"}
BACKS = ("small_thin","crowded","confusion","coverage","imaging","task_preserve")
HEADS = {"cls":"classification","det":"detection","seg":"segmentation"}
FORMAT = "voc-epoch21-verified-replacement-v1"


def _require(passed, message):
    if not passed:
        raise ValueError(message)


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _bits(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _changed(old, new):
    return (_bits(old).reshape(-1,old.element_size()) != _bits(new).reshape(-1,new.element_size())).any(dim=1)


def _tensor_sha(t):
    return hashlib.sha256(memoryview(_bits(t).numpy())).hexdigest()


def _selection(names, available):
    if names is None:
        return ()
    if isinstance(names,str):
        names = [] if names in ("", "base", "baseline", "none", "original") else names.split("+")
    names = tuple(names)
    _require(len(set(names))==len(names) and set(names)<=set(available), f"Invalid selection {names}")
    return tuple(n for n in available if n in names)


def _disjoint_union(parts):
    merged = {}
    for part in parts:
        overlap = merged.keys() & part.keys()
        _require(not overlap, f"Overlapping tensor edits: {sorted(overlap)}")
        merged.update(part)
    return merged


def _full_equal(first, second):
    _require(first.keys()==second.keys(), "Checkpoint metadata layout mismatch")
    _require(all(first[k]==second[k] for k in first if k!="model"), "Checkpoint metadata mismatch")
    a,b=first["model"],second["model"]
    _require(a.keys()==b.keys(), "State layout mismatch")
    for k in a:
        _require(_same(a[k],b[k]), f"Tensor mismatch: {k}")


class MixAssembler:
    """Keep one mmap'ed baseline and only the changed tensors of each selected source."""
    def __init__(self, base_path, backbone_dir, head_dir, historical_path=None):
        self.base_path = Path(base_path)
        self.back_dir, self.head_dir = Path(backbone_dir), Path(head_dir)
        self.historical_path = Path(historical_path) if historical_path else Path(__file__).with_name("historical_head.pth")
        _require(_sha(self.base_path)==BASE_SHA,"Incorrect source epoch-21 SHA256")
        self.base = _load(self.base_path)
        _require(self.base["epoch"]==20,"Incorrect zero-based source epoch")
        self.parts = {}
        self.sources = {}

    def _historical(self):
        cp=_load(self.historical_path)
        _require(cp["base_sha256"]==BASE_SHA and cp["source_checkpoint_sha256"]==HIST_SHA,
                 "Unexpected historical source checkpoint")
        base=self.base["model"]
        bias, scales="heads.segmentation.classifier.bias","heads.detection.scales"
        _require(cp["model"].keys()=={bias,scales},"Incorrect historical edit keys")
        reference=base[bias].clone()
        reference[0]-=1.
        known_scales=base[scales].new_tensor([.9728943705558777,.9913594126701355,.9816946983337402,
                                             .9634724259376526,1.0361511707305908])
        _require(_same(cp["model"][bias],reference) and _same(cp["model"][scales],known_scales),
                 "Historical checkpoint tensors differ from the verified manifest")
        self.sources["historical"]=dict(sha256=_sha(self.historical_path),source_checkpoint_sha256=HIST_SHA)
        return {k:v.clone() for k,v in cp["model"].items()}

    def _part(self, family, name):
        if name in self.parts:
            return self.parts[name]
        if name=="historical":
            self.parts[name]=self._historical()
            return self.parts[name]
        if family=="backbone":
            root=self.back_dir
            meta=json.loads((root/"权重"/f"{name}.json").read_bytes())
            _require(meta["base_sha256"]==BASE_SHA and meta["checkpoint"]==name+".pth" and
                     meta["all_other_tensors_identical"] is True, f"Backbone metadata mismatch: {name}")
            counts={k:r["changed"] for k,r in meta["changes"].items()}
            prefix="backbone."
            marker="backbone_edit"
        else:
            root=self.head_dir
            meta=json.loads((root/"weights_verified.json").read_bytes())[name]
            counts=meta["changed"]
            prefix="heads." if name=="all_heads" else "heads."+HEADS[name]+"."
            marker="task_head_edit"
        path=root/"权重"/f"{name}.pth"
        digest=_sha(path)
        _require(digest==meta["sha256"] and counts and all(k.startswith(prefix) for k in counts),
                 f"Unverified source metadata or file SHA: {name}")
        cp=_load(path)
        _require(cp[marker]==name and cp["source_sha256"]==BASE_SHA and cp["joint_recipe"]==RULE and
                 cp["args"]==self.base["args"] and cp["epoch"]==self.base["epoch"], f"Source metadata mismatch: {name}")
        current, base=cp["model"], self.base["model"]
        _require(current.keys()==base.keys() and counts.keys()<=base.keys(),f"Wrong state layout: {name}")
        values={}
        for key, old in base.items():
            new=current[key]
            if key not in counts:
                _require(_same(old,new),f"Unreported source mutation: {name}/{key}")
                continue
            _require(new.dtype==old.dtype and new.shape==old.shape and new.is_floating_point() and
                     bool(torch.isfinite(new).all()), f"Incompatible tensor: {name}/{key}")
            _require(int(_changed(old,new).sum())==counts[key] and counts[key]>0, f"Wrong change count: {name}/{key}")
            values[key]=new.clone()
        self.sources[name]=dict(sha256=digest,changes=counts)
        if name=="all_heads":
            separate=_disjoint_union(self._part("head",n) for n in HEADS)
            _require(separate.keys()==values.keys() and all(_same(v,separate[k]) for k,v in values.items()),
                     "All-heads checkpoint disagrees with its three constituents")
        self.parts[name]=values
        return values

    def _selections(self, backbone, heads):
        b=_selection(backbone,BACKS)
        h=_selection(heads,(*HEADS,"all_heads","historical"))
        _require((not {"all_heads","historical"}.intersection(h)) or len(h)==1,
                 "Historical and complete-head configurations must each occupy their own column")
        return b,h

    def _edits(self, backbone, heads):
        b,h=self._selections(backbone,heads)
        return _disjoint_union([self._part("backbone",n) for n in b]+[self._part("head",n) for n in h])

    def state_dict(self, backbone="baseline", heads="baseline"):
        return {**self.base["model"],**self._edits(backbone,heads)}

    def backbone_state_dict(self, backbone="baseline"):
        return {k.removeprefix("backbone."):v for k,v in self.state_dict(backbone,"baseline").items() if k.startswith("backbone.")}

    def head_state_dict(self, heads="baseline"):
        return {k.removeprefix("heads."):v for k,v in self.state_dict("baseline",heads).items() if k.startswith("heads.")}

    def load_into(self, model, backbone="baseline", heads="baseline"):
        return model.load_state_dict(self.state_dict(backbone,heads),strict=True)

    def audit_all(self):
        for n in BACKS:
            self._part("backbone",n)
        for n in (*HEADS,"all_heads","historical"):
            self._part("head",n)
        return self.sources.copy()

    def export_winner(self, backbone, heads, output_dir):
        b,h=self._selections(backbone,heads)
        edits=self._edits(b,h)
        info=dict(source_sha256=BASE_SHA,joint_recipe=RULE,backbone_edits=list(b),head_edits=list(h),
                  contributing_sources={n:self.sources[n] for n in (*b,*h)})
        checkpoint=dict(model=self.state_dict(b,h),args=self.base["args"],epoch=self.base["epoch"],**info)
        entries={}
        for k,v in edits.items():
            old=self.base["model"][k]
            pos=_changed(old,v).nonzero().flatten()
            n=int(pos.numel())
            entry=dict(shape=list(v.shape),dtype=str(v.dtype),sha256=_tensor_sha(v),changed=n)
            if n*(4+v.element_size())<v.numel()*v.element_size() and v.numel()<2**31:
                entry.update(mode="indexed",indices=pos.to(torch.int32),values=v.flatten()[pos].clone())
            else:
                entry.update(mode="dense",values=v.contiguous().clone())
            entries[k]=entry
        out=Path(output_dir)
        out.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory(dir=out) as tmp:
            full,patch,manifest=(Path(tmp)/n for n in ("winner.pth","winner_patch.pth","winner_manifest.json"))
            torch.save(checkpoint,full)
            torch.save(dict(format=FORMAT,metadata=info,entries=entries),patch)
            disk=_load(full)
            _full_equal(checkpoint,disk)
            restored=restore_checkpoint(self.base_path,patch)
            _full_equal(disk,restored)
            del disk,restored
            record=dict(**info,checkpoint=full.name,checkpoint_sha256=_sha(full),checkpoint_bytes=full.stat().st_size,
                        patch=patch.name,patch_sha256=_sha(patch),patch_bytes=patch.stat().st_size,
                        state_entries=len(checkpoint["model"]),changed_elements={k:r["changed"] for k,r in entries.items()},
                        full_and_restored_bitwise_identical=True)
            manifest.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
            for p in (full,patch,manifest):
                p.replace(out/p.name)
        return record


def restore_checkpoint(base_path, patch_path):
    _require(_sha(base_path)==BASE_SHA,"Incorrect source SHA for restore")
    base=_load(base_path)
    package=_load(patch_path)
    _require(package["format"]==FORMAT,"Incompatible portable patch")
    info=package["metadata"]
    _require(info["source_sha256"]==BASE_SHA and info["joint_recipe"]==RULE, "Patch metadata mismatch")
    state=dict(base["model"])
    for k,r in package["entries"].items():
        _require(k in state and k.startswith(("heads.","backbone.")),f"Unrecognized patch key: {k}")
        old=state[k]
        _require(list(old.shape)==r["shape"] and str(old.dtype)==r["dtype"] and old.dtype==r["values"].dtype,
                 f"Incompatible replacement: {k}")
        if r["mode"]=="indexed":
            ix=r["indices"].long()
            _require(ix.ndim==1 and ix.numel()==r["changed"] and ix.numel()==r["values"].numel() and
                     ix.numel()>0 and ix.min()>=0 and ix.max()<old.numel() and bool((ix[1:]>ix[:-1]).all()),
                     f"Invalid sparse indices: {k}")
            v=old.contiguous().clone()
            v.view(-1)[ix]=r["values"]
        else:
            _require(r["mode"]=="dense" and r["values"].shape==old.shape, f"Invalid dense replacement: {k}")
            v=r["values"]
        _require(_tensor_sha(v)==r["sha256"] and int(_changed(old,v).sum())==r["changed"],f"Corrupt replacement: {k}")
        state[k]=v
    return dict(model=state,args=base["args"],epoch=base["epoch"],**info)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["restore"])
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--patch",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    _require(args.output.resolve() not in {args.base.resolve(),args.patch.resolve()},"Output overlaps input")
    result=restore_checkpoint(args.base,args.patch)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        candidate=Path(tmp)/"restored.pth"
        torch.save(result,candidate)
        reread=_load(candidate)
        _full_equal(result,reread)
        del reread
        candidate.replace(args.output)
