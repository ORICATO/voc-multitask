param(
  [Parameter(Mandatory=$true)][string]$Image,
  [ValidateSet('S+','S','Loc','Balance','Lite')][string]$Recipe = 'S+',
  [string]$OutputPath = "",
  [string]$PythonPath = "D:/anaconda3/envs/myenv/python.exe"
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "请通过 -PythonPath 提供已安装依赖的 Python 解释器" }
$cvDir = Split-Path $PythonPath -Parent
$base = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$vendor = Join-Path $base "tmp/clean_plant3_local_replay/vendor"
$libs = Join-Path $base "tmp/ep27_validation_search/calibration_libs"
$originalPath=$env:PATH
$originalPyPath=$env:PYTHONPATH
$originalEncoding=$env:PYTHONIOENCODING
try {
  $env:PATH = "$cvDir;$cvDir/Library/bin;$cvDir/Scripts;$env:PATH"
  if ((Test-Path -LiteralPath $vendor) -and (Test-Path -LiteralPath $libs)) { $env:PYTHONPATH = "$vendor;$libs;$env:PYTHONPATH" }
  $env:PYTHONIOENCODING = "utf-8"
  if (-not $OutputPath) { $OutputPath=Join-Path $PSScriptRoot ("单图结果_" + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
  & $PythonPath -B (Join-Path $PSScriptRoot "源码/plus.py") --full (Join-Path $PSScriptRoot "E27C-Splus.pth") --recipe $Recipe --image $Image --output $OutputPath
  if ($LASTEXITCODE -ne 0) { throw '推理失败，请检查权重、图片和输出目录。' }
} finally {
  $env:PATH=$originalPath
  $env:PYTHONPATH=$originalPyPath
  $env:PYTHONIOENCODING=$originalEncoding
}
