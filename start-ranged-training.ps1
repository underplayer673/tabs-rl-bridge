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

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'
$stdout = Join-Path $PSScriptRoot 'trainer.stdout.log'
$stderr = Join-Path $PSScriptRoot 'trainer.stderr.log'
$arguments = @(
    $trainer,
    '--profile', 'ranged',
    '--model', (Join-Path $PSScriptRoot 'tabs_ranged_cpu.pt'),
    '--best-model', (Join-Path $PSScriptRoot 'tabs_ranged_cpu_best.pt'),
    '--metrics', (Join-Path $PSScriptRoot 'training_metrics_ranged.csv'),
    '--action-interval', '0.10',
    '--eval-every-episodes', '20',
    '--eval-episodes', '12',
    '--curriculum-passes', '2',
    '--rollback-on-degradation',
    '--rollback-drop', '0.34'
)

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
    throw "Ranged trainer exited with code $($process.ExitCode)."
}

Write-Host "Ranged CPU trainer started. PID=$($process.Id)"
Write-Host "Stats: .\show-training-stats.ps1"
