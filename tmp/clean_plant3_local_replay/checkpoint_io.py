"""Byte-exact delta transport for torch.save ZIP files. No torch dependency."""

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import zipfile


_CHUNK = 1 << 20
_FORMAT = "torch-zip-byte-layout-v1"


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(data)
    return digest.hexdigest()


def _distinct(paths):
    paths = [Path(p).resolve() for p in paths]
    for i, path in enumerate(paths):
        for other in paths[:i]:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError(f"Input and output paths must be distinct: {path}")


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Unexpected end of checkpoint or layout")
    return data


def _entries(path):
    with zipfile.ZipFile(path) as archive, open(path, "rb") as raw:
        entries = []
        for info in sorted(archive.infolist(), key=lambda entry: entry.header_offset):
            raw.seek(info.header_offset)
            header = _read(raw, 30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid local ZIP header")
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            start = raw.tell() + name_len + extra_len
            name = info.filename.partition("/")[2] or info.filename
            entries.append((name, info, start))
        return entries


def _fingerprint(info):
    return info.file_size, info.CRC, info.compress_type, info.compress_size


def _same(source, target, src, dst, size):
    source.seek(src)
    target.seek(dst)
    while size:
        n = min(size, _CHUNK)
        if _read(source, n) != _read(target, n):
            return False
        size -= n
    return True


def _xor(a, b):
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def _transfer(source, size, sink, mask=None):
    while size:
        n = min(size, _CHUNK)
        data = _read(source, n)
        if mask is not None:
            data = _xor(data, _read(mask, n))
        sink(data)
        size -= n


def _temp(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        return Path(t.name)


def _install(temp, path):
    # Hard-link publication is atomic and refuses to replace an existing file.
    try:
        os.link(temp, path)
    except FileExistsError:
        if _sha(temp) != _sha(path):
            raise FileExistsError(f"Refusing to overwrite an existing file: {path}")
    except OSError:
        # Some mounted cloud volumes lack hard links. Reserve the destination
        # exclusively before atomically moving the verified file into place.
        try:
            with open(path, "xb"):
                pass
        except FileExistsError:
            if _sha(temp) != _sha(path):
                raise
            return
        try:
            os.replace(temp, path)
        except OSError:
            Path(path).unlink(missing_ok=True)
            raise


def _zipinfo(name):
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def _encode(base_path, edited_path, layout_path):
    base_size = os.path.getsize(base_path)
    edited_size = os.path.getsize(edited_path)
    manifest = dict(format=_FORMAT, base_size=base_size, edited_size=edited_size,
                    base_sha256=_sha(base_path), edited_sha256=_sha(edited_path), ops=[])
    named = {}
    exact = {}
    for name, info, start in _entries(base_path):
        named[name] = (info, start)
        exact.setdefault(_fingerprint(info), []).append(start)
    ops = manifest["ops"]
    with (open(base_path, "rb") as source, open(edited_path, "rb") as target,
          zipfile.ZipFile(layout_path, "w", allowZip64=True) as layout):
        with layout.open(_zipinfo("payload"), "w", force_zip64=True) as payload:
            def literal(start, size):
                if size:
                    target.seek(start)
                    _transfer(target, size, payload.write)
                    ops.append(["literal", size])

            cursor = 0
            for name, info, start in _entries(edited_path):
                if start < cursor or start + info.compress_size > edited_size:
                    raise ValueError("Invalid checkpoint ZIP entry bounds")
                literal(cursor, start - cursor)
                size = info.compress_size
                cursor = start + size
                if not size:
                    continue
                same_name = named.get(name)
                possible = exact.get(_fingerprint(info), [])
                if same_name and _fingerprint(same_name[0]) == _fingerprint(info):
                    possible = [same_name[1], *possible]
                match = next((p for p in possible if _same(source, target, p, start, size)), None)
                if match is not None:
                    ops.append(["base", size, match])
                elif (same_name and info.compress_type == zipfile.ZIP_STORED
                      and same_name[0].compress_type == zipfile.ZIP_STORED
                      and same_name[0].compress_size == size):
                    src = same_name[1]
                    source.seek(src)
                    target.seek(start)
                    _transfer(target, size, payload.write, mask=source)
                    ops.append(["xor", size, src])
                else:
                    literal(start, size)
            literal(cursor, edited_size - cursor)
        layout.writestr(_zipinfo("manifest.json"), json.dumps(manifest, separators=(",", ":")))
    return manifest


def _replay(base_path, layout_path, sink):
    with zipfile.ZipFile(layout_path) as layout, open(base_path, "rb") as base:
        manifest = json.loads(layout.read("manifest.json"))
        if manifest["format"] != _FORMAT:
            raise ValueError("Unsupported checkpoint layout")
        base_size = os.path.getsize(base_path)
        if base_size != manifest["base_size"] or _sha(base_path) != manifest["base_sha256"]:
            raise ValueError("Baseline size or SHA-256 mismatch")
        digest = hashlib.sha256()
        def write(data):
            digest.update(data)
            if sink is not None:
                sink(data)
        written = 0
        with layout.open("payload") as payload:
            for op, size, *args in manifest["ops"]:
                if size <= 0 or written + size > manifest["edited_size"]:
                    raise ValueError("Invalid reconstruction extent")
                if op in ("base", "xor") and len(args) == 1 and 0 <= args[0] <= base_size - size:
                    base.seek(args[0])
                    _transfer(base, size, write, mask=payload if op == "xor" else None)
                elif op == "literal" and not args:
                    _transfer(payload, size, write)
                else:
                    raise ValueError("Invalid reconstruction operation")
                written += size
            if payload.read(1):
                raise ValueError("Unexpected trailing layout payload")
        if written != manifest["edited_size"] or digest.hexdigest() != manifest["edited_sha256"]:
            raise ValueError("Restored file size or SHA-256 mismatch")
    return {k: v for k, v in manifest.items() if k != "ops"}


def make_layout(base_path, edited_path, layout_path):
    """Encode and replay-verify the delta before publishing the layout."""
    _distinct((base_path, edited_path, layout_path))
    temp = _temp(layout_path)
    try:
        _encode(base_path, edited_path, temp)
        metadata = _replay(base_path, temp, None)
        _install(temp, layout_path)
        return metadata
    finally:
        temp.unlink(missing_ok=True)


def restore_layout(base_path, layout_path, output_path):
    """Check baseline hash, reconstruct and verify, then publish the full file."""
    _distinct((base_path, layout_path, output_path))
    temp = _temp(output_path)
    try:
        with open(temp, "wb") as stream:
            metadata = _replay(base_path, layout_path, stream.write)
        _install(temp, output_path)
        return metadata
    finally:
        temp.unlink(missing_ok=True)
