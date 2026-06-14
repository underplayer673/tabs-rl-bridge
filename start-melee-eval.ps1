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

$best = Join-Path $PSScriptRoot 'tabs_melee_cpu_best.pt'
$latest = Join-Path $PSScriptRoot 'tabs_melee_cpu.pt'
$model = if (Test-Path $best) { $best } else { $latest }
if (-not (Test-Path $model)) {
    throw 'No melee checkpoint found. Run .\start-melee-training.ps1 first.'
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'
$stdout = Join-Path $PSScriptRoot 'trainer.stdout.log'
$stderr = Join-Path $PSScriptRoot 'trainer.stderr.log'
$arguments = @($trainer, '--eval', '--profile', 'melee', '--model', $model)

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
    throw "Melee eval exited with code $($process.ExitCode)."
}

Write-Host "Melee eval started. PID=$($process.Id)"
Write-Host "Model: $model"
