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
    '--profile', 'melee',
    '--model', (Join-Path $PSScriptRoot 'tabs_melee_v2_cpu.pt'),
    '--best-model', (Join-Path $PSScriptRoot 'tabs_melee_v2_cpu_best.pt'),
    '--metrics', (Join-Path $PSScriptRoot 'training_metrics_melee_v2.csv'),
    '--action-interval', '0.08',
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
    throw "Melee v2 trainer exited with code $($process.ExitCode)."
}

Write-Host "Melee v2 CPU trainer started. PID=$($process.Id)"
Write-Host "Stats: .\show-training-stats.ps1"
