param(
    [Parameter(Mandatory=$true)][string]$Image,
    [Parameter(Mandatory=$true)][string]$Destination,
    [ValidateSet('all_576','all_544','all_608','shared_512')][string]$Recipe = 'all_576',
    [string]$Checkpoint,
    [string]$Python = 'D:/anaconda3/envs/myenv/python.exe'
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$envRoot = Split-Path -Parent $Python
if ($envRoot -and (Test-Path -LiteralPath $envRoot)) {
    $env:PATH = "$envRoot;$envRoot/Library/bin;$envRoot/Scripts;$env:PATH"
}
$vendor = Join-Path $workspace 'tmp/clean_plant3_local_replay/vendor'
$extra = Join-Path $workspace 'tmp/ep27_validation_search/calibration_libs'
$env:PYTHONPATH = "$vendor;$extra;$env:PYTHONPATH"
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '3'
$parameters = @('-B', '-u', (Join-Path $PSScriptRoot '源码/predict_one.py'), '--image', $Image,
                '--output', $Destination, '--recipe', $Recipe)
if ($Checkpoint) { $parameters += @('--checkpoint', $Checkpoint) }
& $Python @parameters
if ($LASTEXITCODE -ne 0) { throw "Prediction failed with exit code $LASTEXITCODE." }
