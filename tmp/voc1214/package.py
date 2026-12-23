import json,zipfile,os,sys,hashlib,subprocess
from pathlib import Path
src=Path('outputs/VOC_1214').resolve()
archive=src/'VOC_Multitask_Source.zip'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
files=[*src.joinpath('src').rglob('*.py'),src/'src/demo.html',src/'src/teacher_rt/LICENSE',src/'src/teacher_rt/README.md',src/'requirements.txt',src/'README.md',src/'评估约定.md',src/'examples.txt']
files.extend(src.joinpath('splits').glob('*'))
files.extend(src.joinpath('recipe').glob('*.json'))
files.extend([src/'experiments'/f for f in ('commands.json','development.csv','development_by_fold.csv','checkpoint_scores.csv','environment.json','starts.csv','stages.csv')])
if not (src/'examples.txt').exists():files.remove(src/'examples.txt')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
    for f in sorted(files):
        rel=f.relative_to(src).as_posix()
        assert f.is_file() and f.suffix not in ('.pt','.pth','.safetensors','.bin','.png','.jpg','.pyc','.zip')
        assert f.stat().st_size<4_000_000 and '__pycache__' not in rel
        z.write(f,'VOC_Multitask/'+rel)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(set(z.namelist()))==len(files)
    for f in files:
        assert hashlib.sha256(z.read('VOC_Multitask/'+f.relative_to(src).as_posix())).hexdigest()==sha(f)
    if '--test' in sys.argv:
        out=Path(__file__).parent/'source_test'
        out.mkdir(exist_ok=True)
        z.extractall(out)
        subprocess.run([sys.executable,'-B',str(out/'VOC_Multitask/src/reproduce.py'),'check'],check=True)
print('SOURCE_VERIFIED',archive.name,archive.stat().st_size,len(files),sha(archive))
