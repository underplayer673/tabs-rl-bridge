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
$stdout = Join-Path $PSScriptRoot 'demo-record.stdout.log'
$stderr = Join-Path $PSScriptRoot 'demo-record.stderr.log'
$demo = Join-Path $PSScriptRoot 'human_melee_demo.jsonl'

$arguments = @(
    '-u',
    $trainer,
    '--record-demo', $demo,
    '--profile', 'melee',
    '--memory-steps', '8'
)

$process = Start-Process -FilePath $python `
    -ArgumentList $arguments `
    -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

Start-Sleep -Seconds 2
if ($process.HasExited) {
    Get-Content $stderr -ErrorAction SilentlyContinue
    throw "Demo recorder exited with code $($process.ExitCode)."
}

Write-Host "Demo recorder started. PID=$($process.Id)"
Write-Host "In TABS: possess unit, press R, play. Stop: .\stop-training.ps1"
Write-Host "Demo file: $demo"
