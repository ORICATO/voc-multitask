@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=4"
python -u -B "local\run.py" demo --open %*
if errorlevel 1 pause
endlocal
