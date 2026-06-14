$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'install-cuda-torch.log'

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Installing CUDA PyTorch cu130 with raw progress..." | Tee-Object -FilePath $log
& $python -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu130 --progress-bar raw 2>&1 |
    Tee-Object -FilePath $log -Append
$exit = $LASTEXITCODE
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] pip exit code: $exit" | Tee-Object -FilePath $log -Append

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
exit $exit
