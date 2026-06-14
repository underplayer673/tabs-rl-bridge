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

$demo = Join-Path $PSScriptRoot 'human_melee_demo.jsonl'
if (-not (Test-Path $demo)) {
    throw "No demo file found: $demo. Run .\start-demo-recording.ps1 first."
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'
$stdout = Join-Path $PSScriptRoot 'trainer.stdout.log'
$stderr = Join-Path $PSScriptRoot 'trainer.stderr.log'
$arguments = @(
    '-u',
    $trainer,
    '--profile', 'melee',
    '--device', 'cuda',
    '--model', (Join-Path $PSScriptRoot 'tabs_melee_skill_demo_gpu.pt'),
    '--best-model', (Join-Path $PSScriptRoot 'tabs_melee_skill_demo_gpu_best.pt'),
    '--metrics', (Join-Path $PSScriptRoot 'training_metrics_melee_skill_demo_gpu.csv'),
    '--memory-steps', '8',
    '--demo', $demo,
    '--demo-pretrain-steps', '1200',
    '--time-scale', '4.0',
    '--batch-size', '256',
    '--updates-per-step', '4',
    '--priority-alpha', '0.5',
    '--replay-size', '200000',
    '--epsilon-decay-steps', '200000',
    '--action-interval', '0.07',
    '--eval-every-episodes', '30',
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
    throw "Melee demo GPU trainer exited with code $($process.ExitCode)."
}

Write-Host "Melee demo GPU trainer started. PID=$($process.Id)"
Write-Host "Stats: .\show-training-stats.ps1"
