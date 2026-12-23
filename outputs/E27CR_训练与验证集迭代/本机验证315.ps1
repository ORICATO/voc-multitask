param(
  [string]$DataRoot = $env:VOC_DATA,
  [string]$OutputPath = "",
  [string]$PythonPath = "D:/anaconda3/envs/myenv/python.exe",
  [switch]$CheckHashes
)
$ErrorActionPreference = 'Stop'
if (-not $DataRoot) { $DataRoot = Join-Path $PSScriptRoot 'VOCdataset' }
if (-not (Test-Path -LiteralPath (Join-Path $DataRoot 'split_trainval.txt') -PathType Leaf)) { throw '请用 -DataRoot 指定含 split_trainval.txt 的 VOCdataset 文件夹。' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw '请用 -PythonPath 指定已安装依赖的 Python 解释器。' }
if (-not $OutputPath) { $OutputPath = Join-Path $PSScriptRoot ('验证复跑_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
if (Test-Path -LiteralPath $OutputPath) { throw '输出目录已存在，请另选新目录。' }
$runtime = Split-Path $PythonPath -Parent
$base = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$vendor = Join-Path $base 'tmp/clean_plant3_local_replay/vendor'
$libs = Join-Path $base 'tmp/ep27_validation_search/calibration_libs'
$oldPath = $env:PATH
$oldPy = $env:PYTHONPATH
$oldEncoding = $env:PYTHONIOENCODING
$oldRoot = $env:VOC_DATA
$oldBLAS = $env:OPENBLAS_NUM_THREADS
try {
  $env:PATH = "$runtime;$runtime/Library/bin;$runtime/Scripts;$env:PATH"
  if ((Test-Path -LiteralPath $vendor) -and (Test-Path -LiteralPath $libs)) { $env:PYTHONPATH = "$vendor;$libs;$env:PYTHONPATH" }
  $env:VOC_DATA = (Resolve-Path -LiteralPath $DataRoot).Path
  $env:PYTHONIOENCODING = 'utf-8'
  $env:OPENBLAS_NUM_THREADS = '1'
  & $PythonPath -B -u (Join-Path $PSScriptRoot '源码/verify_r.py') --batch 4 --variants R Loc --output $OutputPath --store
  if ($LASTEXITCODE -ne 0) { throw '验证运行失败。请检查权重、训练验证集路径和运行依赖。' }
  if ($CheckHashes) {
    & $PythonPath -B (Join-Path $PSScriptRoot '源码/validate_replay.py') --output $OutputPath --record (Join-Path $OutputPath '逐图复核.json')
    if ($LASTEXITCODE -ne 0) { throw '逐图结果与记录存在差异。请核对硬件、精度和依赖版本。' }
  }
  Write-Output (Join-Path $OutputPath 'final.json')
} finally {
  $env:PATH = $oldPath
  $env:PYTHONPATH = $oldPy
  $env:PYTHONIOENCODING = $oldEncoding
  $env:VOC_DATA = $oldRoot
  $env:OPENBLAS_NUM_THREADS = $oldBLAS
}
