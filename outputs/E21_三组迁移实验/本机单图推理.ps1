param(
  [Parameter(Mandatory=$true)][string]$Image,
  [ValidateSet('J','NMS','A_shared','A','B_S','B_Plus','B','C0_shared','C0','C_S','C_Plus','C','F')][string]$Variant='C',
  [string]$OutputPath='',
  [string]$PythonPath='D:/anaconda3/envs/myenv/python.exe',
  [string]$E21Weight=''
)
$ErrorActionPreference='Stop'
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw '请用 -PythonPath 提供已安装运行依赖的 Python 解释器。' }
if (-not (Test-Path -LiteralPath $Image -PathType Leaf)) { throw '图片路径无效。' }
$bundle=Join-Path $PSScriptRoot 'E21-ABC.pth'
$base=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$vendor=Join-Path $base 'tmp/clean_plant3_local_replay/vendor'
$libs=Join-Path $base 'tmp/ep27_validation_search/calibration_libs'
$cvDir=Split-Path $PythonPath -Parent
$originalPath=$env:PATH
$originalPyPath=$env:PYTHONPATH
$originalEncoding=$env:PYTHONIOENCODING
$originalWeight=$env:E21_WEIGHTS
try {
    $env:PATH="$cvDir;$cvDir/Library/bin;$cvDir/Scripts;$env:PATH"
    if ((Test-Path -LiteralPath $vendor) -and (Test-Path -LiteralPath $libs)) { $env:PYTHONPATH="$vendor;$libs;$env:PYTHONPATH" }
    $env:PYTHONIOENCODING='utf8'
    if ($E21Weight -or -not (Test-Path -LiteralPath $bundle -PathType Leaf)) {
        $bundle=Join-Path $PSScriptRoot 'E21-ABC-增量.pth'
        if (-not $E21Weight) {$E21Weight=$originalWeight}
        if (-not $E21Weight) {$E21Weight=Join-Path $base 'tmp/epoch21_cloud_review/best_epoch21_model.pth'}
        if (-not (Test-Path -LiteralPath $E21Weight -PathType Leaf)) { throw '增量包需要用 -E21Weight 提供原始 best_epoch21_model.pth。' }
        $env:E21_WEIGHTS=(Resolve-Path -LiteralPath $E21Weight).Path
    }
    if (-not $OutputPath) { $OutputPath=Join-Path $PSScriptRoot ($Variant+'_单图结果_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')) }
    if (Test-Path -LiteralPath $OutputPath) { throw '输出目录已存在，请指定新目录。' }
    & $PythonPath -B (Join-Path $PSScriptRoot '源码/deploy.py') --weights $bundle --variant $Variant --image $Image --output $OutputPath
    if ($LASTEXITCODE -ne 0) { throw '推理失败，请检查权重、图片和运行依赖。' }
} finally {
    $env:PATH=$originalPath
    $env:PYTHONPATH=$originalPyPath
    $env:PYTHONIOENCODING=$originalEncoding
    $env:E21_WEIGHTS=$originalWeight
}
