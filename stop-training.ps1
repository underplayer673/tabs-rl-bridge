$endpoint = Get-NetUDPEndpoint -LocalPort 5000 -ErrorAction SilentlyContinue
if (-not $endpoint) {
    Write-Host 'Тренер не запущен.'
    exit 0
}

$process = Get-Process -Id $endpoint.OwningProcess -ErrorAction SilentlyContinue
if (-not $process -or $process.ProcessName -ne 'python') {
    throw "UDP 5000 занят неизвестным процессом PID=$($endpoint.OwningProcess)."
}

Stop-Process -Id $process.Id -Force
Write-Host "Тренер остановлен. PID=$($process.Id)"
