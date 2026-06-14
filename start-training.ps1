$ErrorActionPreference = 'Stop'

$endpoint = Get-NetUDPEndpoint -LocalPort 5000 -ErrorAction SilentlyContinue
if ($endpoint) {
    $process = Get-Process -Id $endpoint.OwningProcess -ErrorAction SilentlyContinue
    if ($process -and $process.ProcessName -eq 'python') {
        Stop-Process -Id $process.Id -Force
        Start-Sleep -Milliseconds 500
    }
    else {
        throw "UDP 5000 уже занят процессом PID=$($endpoint.OwningProcess)."
    }
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$stdout = Join-Path $PSScriptRoot 'trainer.stdout.log'
$stderr = Join-Path $PSScriptRoot 'trainer.stderr.log'
$trainer = Join-Path $PSScriptRoot 'train_cpu.py'

$process = Start-Process -FilePath $python `
    -ArgumentList $trainer `
    -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

Start-Sleep -Seconds 3
if ($process.HasExited) {
    Get-Content $stderr -ErrorAction SilentlyContinue
    throw "Тренер завершился с кодом $($process.ExitCode)."
}

Write-Host "CPU Rainbow-lite запущен. PID=$($process.Id)"
Write-Host "Статистика: .\show-training-stats.ps1"
