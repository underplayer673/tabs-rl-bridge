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

$best = Join-Path $PSScriptRoot 'tabs_ranged_cpu_best.pt'
$latest = Join-Path $PSScriptRoot 'tabs_ranged_cpu.pt'
$model = if (Test-Path $best) { $best } else { $latest }
if (-not (Test-Path $model)) {
    throw 'No ranged checkpoint found. Run .\start-ranged-training.ps1 first.'
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'
$stdout = Join-Path $PSScriptRoot 'trainer.stdout.log'
$stderr = Join-Path $PSScriptRoot 'trainer.stderr.log'
$arguments = @($trainer, '--eval', '--profile', 'ranged', '--model', $model)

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
    throw "Ranged eval exited with code $($process.ExitCode)."
}

Write-Host "Ranged eval started. PID=$($process.Id)"
Write-Host "Model: $model"
