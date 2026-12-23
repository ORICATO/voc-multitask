@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=4"
set "PYTHONDONTWRITEBYTECODE=1"
python -u -B "tools\run.py" demo --open %*
if errorlevel 1 pause
endlocal
