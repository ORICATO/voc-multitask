"""Restore both cloud winners from the exact source checkpoint and cloud-returned patches."""
import argparse
from contextlib import chdir
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import assemble_mix as mix


HERE = Path(__file__).resolve().parent
GROUPS = {"local_heads": ["det", "seg"], "historical_head": ["historical"]}


def verify_weights(restored, source, package, manifest):
    states, original = restored["model"], source["model"]
    entries = package["entries"]
    if len(states) != manifest["state_entries"] or states.keys() != original.keys():
        raise ValueError("Checkpoint state layout differs from the cloud manifest")
    if set(entries) != set(manifest["changed_elements"]):
        raise ValueError("Cloud manifest and patch disagree on which tensors changed")
    for k, value in states.items():
        if k not in entries:
            if not mix._same(value, original[k]):
                raise ValueError(f"Unchanged tensor differs from the base: {k}")
            continue
        if mix._tensor_sha(value) != entries[k]["sha256"]:
            raise ValueError(f"Tensor bytes differ from the cloud patch: {k}")
        if int(mix._changed(original[k], value).sum()) != manifest["changed_elements"][k]:
            raise ValueError(f"Incorrect number of changed elements: {k}")


def restore_one(base_path, source, root, group, expected):
    folder = root/"winners"/group
    manifest = json.loads((folder/"winner_manifest.json").read_bytes())
    patch, dest = folder/"winner_patch.pth", folder/"winner.pth"
    if manifest["backbone_edits"] != ["confusion"] or manifest["head_edits"] != GROUPS[group]:
        raise ValueError(f"Unexpected selection for {group}")
    if manifest["source_sha256"] != mix.BASE_SHA or manifest["joint_recipe"] != mix.RULE:
        raise ValueError(f"Unexpected baseline or inference rules for {group}")
    if manifest["checkpoint_sha256"] != expected["checkpoint_sha256"] or manifest["patch_sha256"] != expected["patch_sha256"]:
        raise ValueError(f"Cloud winner replay record and export manifest disagree for {group}")
    if patch.stat().st_size != manifest["patch_bytes"] or mix._sha(patch) != manifest["patch_sha256"]:
        raise ValueError(f"Corrupt cloud patch: {patch}")
    package = mix._load(patch)
    if any(manifest.get(k) != v for k,v in package["metadata"].items()):
        raise ValueError(f"Wrong cloud patch provenance for {group}")
    restored = mix.restore_checkpoint(base_path, patch)
    verify_weights(restored, source, package, manifest)
    with TemporaryDirectory(dir=folder) as scratch:
        actual = dest if dest.exists() else Path(scratch)/"winner.pth"
        if not dest.exists():
            # torch uses the basename to name every member of its internal ZIP.
            # A non-ASCII path makes some torch versions use the generic "archive/" prefix.
            with chdir(actual.parent):
                torch.save(restored, "winner.pth")
        digest, nbytes = mix._sha(actual), actual.stat().st_size
        reread = mix._load(actual)
        mix._full_equal(reread, restored)
        verify_weights(reread, source, package, manifest)
        del reread
        if digest != manifest["checkpoint_sha256"] or nbytes != manifest["checkpoint_bytes"]:
            raise ValueError(f"{group}: tensors match but whole checkpoint differs; got {digest} ({nbytes} bytes), expected {manifest['checkpoint_sha256']} ({manifest['checkpoint_bytes']} bytes)")
        if actual != dest:
            actual.replace(dest)
    return dict(path=str(dest.relative_to(root)), bytes=nbytes, sha256=digest, patch_sha256=manifest["patch_sha256"],
                state_entries=manifest["state_entries"], changed_elements=manifest["changed_elements"],
                all_tensor_bytes_verified=True, identical_whole_file_to_cloud=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE/"CloudStudio_T4")
    parser.add_argument("--base", type=Path, default=HERE.parents[1]/"tmp/epoch21_cloud_review/best_epoch21_model.pth")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if mix._sha(args.base) != mix.BASE_SHA:
        raise ValueError("Wrong baseline SHA256")
    source = mix._load(args.base)
    checks = json.loads((args.root/"winner_checks.json").read_bytes())
    results = {}
    for group in GROUPS:
        results[group] = restore_one(args.base, source, args.root, group, checks[group])
        print(group, results[group]["sha256"], flush=True)
    record = dict(base_sha256=mix.BASE_SHA, python=platform.python_version(), torch=str(torch.__version__), winners=results)
    result = args.root/"local_weight_verification.json"
    with TemporaryDirectory(dir=args.root) as scratch:
        tmp = Path(scratch)/result.name
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
        tmp.replace(result)


if __name__=="__main__":
    main()
