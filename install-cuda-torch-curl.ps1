$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$downloadDir = Join-Path $PSScriptRoot 'downloads'
$wheel = Join-Path $downloadDir 'torch-2.12.0+cu130-cp311-cp311-win_amd64.whl'
$url = 'https://download-r2.pytorch.org/whl/cu130/torch-2.12.0%2Bcu130-cp311-cp311-win_amd64.whl'
$log = Join-Path $PSScriptRoot 'install-cuda-torch.log'

New-Item -ItemType Directory -Force -Path $downloadDir | Out-Null

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Downloading CUDA PyTorch wheel with curl..." | Tee-Object -FilePath $log
Write-Host ''
Write-Host 'Downloading torch CUDA wheel. curl shows percent, speed and ETA below:' -ForegroundColor Cyan
Write-Host $url
Write-Host ''

& curl.exe -L -C - --fail --output $wheel $url
if ($LASTEXITCODE -ne 0) {
    throw "curl failed with code $LASTEXITCODE"
}

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Download complete: $wheel" | Tee-Object -FilePath $log -Append
Write-Host ''
Write-Host 'Installing local wheel...' -ForegroundColor Cyan

& $python -m pip install --upgrade --force-reinstall $wheel 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) {
    throw "pip install failed with code $LASTEXITCODE"
}

@'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("cuda_version", torch.version.cuda)
print("devices", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
'@ | & $python -

Read-Host 'Done. Press Enter to close'
