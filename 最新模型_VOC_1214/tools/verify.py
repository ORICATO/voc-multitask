"""Verify the documented files without modifying or removing local content."""
import csv
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

base = Path(__file__).resolve().parents[1]
def inspect(row):
    rel, size, expected = row
    try:
        f=(base/rel).resolve(strict=True)
        if not f.is_relative_to(base) or not f.is_file() or f.stat().st_size != int(size):
            return rel
        with f.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest != expected:
            return rel
    except (OSError,ValueError):
        return rel
if __name__ == '__main__':
    with (base/'校验清单.csv').open(encoding='utf-8-sig',newline='') as stream:
        items=list(csv.reader(stream))[1:]
    if not items or len(set(r[0] for r in items))!=len(items):
        raise SystemExit('Invalid or empty manifest')
    with ThreadPoolExecutor(max_workers=5) as pool:
        bad=[name for name in pool.map(inspect,items) if name]
    if bad:
        print('\n'.join(bad))
        raise SystemExit(f'{len(bad)} changed or missing files')
    print(f'SHA-256 OK: {len(items)} files, {sum(int(r[1]) for r in items)} bytes')
