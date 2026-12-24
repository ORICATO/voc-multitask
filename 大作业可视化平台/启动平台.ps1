# Visual platform launcher - auto-detect Python with dependencies
$ErrorActionPreference = 'Stop'
$server = Join-Path $PSScriptRoot 'server.py'

# Build candidate list: pre-configured Python first, then python3 / python on PATH
$candidates = @()
$local = 'C:\Users\ASUS\.workbuddy\binaries\python\versions\3.13.12\python.exe'
if (Test-Path -LiteralPath $local) { $candidates += $local }
foreach ($name in @('python3', 'python')) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
}
if (-not $candidates) {
    Write-Host 'No Python found on this machine.' -ForegroundColor Red
    exit 1
}

# Pick the first interpreter that can import the model dependencies
$py = $null
foreach ($c in $candidates) {
    $check = Start-Process -FilePath $c -ArgumentList @('-c', '"import torch, torchvision, timm, cv2, numpy, PIL, safetensors, scipy"') -Wait -PassThru -NoNewWindow
    if ($check.ExitCode -eq 0) { $py = $c; break }
}
if (-not $py) {
    Write-Host 'Dependency check inconclusive; using first Python found.' -ForegroundColor Yellow
    Write-Host 'Install deps: pip install torch torchvision timm scipy opencv-python-headless safetensors Pillow numpy' -ForegroundColor Yellow
    $py = $candidates[0]
}

$env:PYTHONIOENCODING = 'utf-8'
if (-not $env:PORT) { $env:PORT = '8765' }
# Listen on all interfaces so other computers on the LAN can connect
$env:HOST = '0.0.0.0'
Write-Host "Using Python: $py" -ForegroundColor Cyan
$proc = Start-Process -FilePath $py -ArgumentList @($server) -PassThru -NoNewWindow
Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:$($env:PORT)"
Write-Host 'Opened browser. Close this window to stop the server.' -ForegroundColor Green
Write-Host "LAN access: http://<this-PC-IP>:$($env:PORT)  (allow port in firewall)" -ForegroundColor Yellow
try { Wait-Process -Id $proc.Id }
finally { if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force } }
