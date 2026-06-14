$ErrorActionPreference = 'Stop'

$endpoint = Get-NetUDPEndpoint -LocalPort 5000 -ErrorAction SilentlyContinue
if ($endpoint) {
    $process = Get-Process -Id $endpoint.OwningProcess -ErrorAction SilentlyContinue
    if ($process -and $process.ProcessName -eq 'python') {
        Stop-Process -Id $process.Id -Force
        Start-Sleep -Milliseconds 500
    }
    else {
        throw "UDP 5000 is already used by PID=$($endpoint.OwningProcess)."
    }
}

$best = Join-Path $PSScriptRoot 'tabs_melee_skill_gpu_best.pt'
$latest = Join-Path $PSScriptRoot 'tabs_melee_skill_gpu.pt'
$model = if (Test-Path $best) { $best } else { $latest }
if (-not (Test-Path $model)) {
    throw 'No GPU melee checkpoint found. Run .\start-melee-gpu-training.ps1 first.'
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'
$stdout = Join-Path $PSScriptRoot 'eval-gpu.stdout.log'
$stderr = Join-Path $PSScriptRoot 'eval-gpu.stderr.log'
$arguments = @('-u', $trainer, '--eval', '--profile', 'melee', '--device', 'cuda', '--model', $model, '--memory-steps', '8', '--eval-time-scale', '1.0')

$process = Start-Process -FilePath $python `
    -ArgumentList $arguments `
    -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

Start-Sleep -Seconds 3
if ($process.HasExited) {
    Get-Content $stderr -ErrorAction SilentlyContinue
    throw "Melee GPU eval exited with code $($process.ExitCode)."
}

Write-Host "Melee GPU eval started. PID=$($process.Id)"
Write-Host "Model: $model"
