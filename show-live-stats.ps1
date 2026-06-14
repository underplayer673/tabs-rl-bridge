param(
    [string] $Log = (Join-Path $PSScriptRoot 'trainer.stdout.log'),
    [string] $Metrics = (Join-Path $PSScriptRoot 'training_metrics_melee_v2.csv'),
    [int] $RefreshSeconds = 2
)

$ErrorActionPreference = 'SilentlyContinue'

function Format-Number([object] $value, [int] $digits = 2) {
    if ($null -eq $value -or $value -eq '') { return '-' }
    return ([double]($value.ToString().Replace(',', '.'))).ToString("N$digits")
}

function Get-LogStats([string] $path) {
    if (-not (Test-Path $path)) { return $null }
    $lines = Get-Content $path -Tail 400
    $items = @()
    foreach ($line in $lines) {
        if ($line -match '^\[(?<mode>TRAIN|EVAL)\]\s+step=(?<step>\d+)\s+ep=(?<episode>\d+)\s+SPS=(?<sps>[-\d.,]+)\s+eps=(?<eps>[-\d.,]+)\s+loss=(?<loss>[-\d.,]+)\s+actions=(?<actions>.*)$') {
            $items += [pscustomobject]@{
                mode = $Matches.mode
                step = [int]$Matches.step
                episode = [int]$Matches.episode
                sps = [double]($Matches.sps.Replace(',', '.'))
                epsilon = [double]($Matches.eps.Replace(',', '.'))
                loss = [double]($Matches.loss.Replace(',', '.'))
                actions = $Matches.actions
                raw = $line
            }
        }
    }
    if ($items.Count -eq 0) { return $null }
    return [pscustomobject]@{
        last = $items[-1]
        recent = @($items | Select-Object -Last 50)
    }
}

function Get-CheckpointInfo {
    $files = @(
        'tabs_melee_skill_demo_gpu.pt',
        'tabs_melee_skill_demo_gpu_best.pt',
        'tabs_melee_skill_gpu.pt',
        'tabs_melee_skill_gpu_best.pt',
        'tabs_melee_v2_cpu.pt',
        'tabs_melee_v2_cpu_best.pt',
        'tabs_melee_gpu.pt',
        'tabs_melee_gpu_best.pt',
        'tabs_melee_cpu_best.pt'
    ) | ForEach-Object {
        Get-Item (Join-Path $PSScriptRoot $_) -ErrorAction SilentlyContinue
    }
    if (-not $files) { return @() }
    return $files | Sort-Object LastWriteTime -Descending
}

while ($true) {
    Clear-Host
    $now = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Host "TABS RL Live Stats  $now" -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor DarkCyan

    $endpoint = Get-NetUDPEndpoint -LocalPort 5000
    if ($endpoint) {
        $process = Get-Process -Id $endpoint.OwningProcess
        Write-Host "Trainer: RUNNING  PID=$($endpoint.OwningProcess)  UDP=5000  Process=$($process.ProcessName)" -ForegroundColor Green
    }
    else {
        Write-Host "Trainer: STOPPED  UDP 5000 is free" -ForegroundColor Red
    }

    $logItem = Get-Item $Log
    $metricItem = Get-Item $Metrics
    $logAge = if ($logItem) { [int]((Get-Date) - $logItem.LastWriteTime).TotalSeconds } else { -1 }
    $metricAge = if ($metricItem) { [int]((Get-Date) - $metricItem.LastWriteTime).TotalSeconds } else { -1 }
    $metricStatus = if (-not $metricItem) {
        'missing'
    } elseif ($logItem -and $metricItem.LastWriteTime -lt $logItem.LastWriteTime.AddMinutes(-5)) {
        'STALE'
    } else {
        'fresh'
    }

    Write-Host ""
    Write-Host "Source    : LIVE LOG  ($Log)"
    Write-Host "Log age   : ${logAge}s"
    Write-Host "CSV status: $metricStatus  ($Metrics)"

    $stats = Get-LogStats $Log
    if (-not $stats) {
        Write-Host ""
        Write-Host "No parsable live stats yet. Waiting for trainer output..." -ForegroundColor Yellow
        if (Test-Path $Log) { Get-Content $Log -Tail 12 }
        Start-Sleep -Seconds $RefreshSeconds
        continue
    }

    $last = $stats.last
    $recent = $stats.recent
    $avgSps = ($recent | Measure-Object -Property sps -Average).Average
    $evalRows = @($recent | Where-Object { $_.mode -eq 'EVAL' })
    $trainRows = @($recent | Where-Object { $_.mode -eq 'TRAIN' })

    Write-Host ""
    Write-Host "Mode      : $($last.mode)"
    Write-Host "Step/Ep   : $($last.step) / $($last.episode)"
    Write-Host "SPS       : $(Format-Number $last.sps 1) current | $(Format-Number $avgSps 1) recent avg"
    Write-Host "Epsilon   : $(Format-Number $last.epsilon 3)"
    Write-Host "Loss      : $(Format-Number $last.loss 4)"
    Write-Host "Actions   : $($last.actions)"
    Write-Host "Recent    : train rows $($trainRows.Count), eval rows $($evalRows.Count)"

    $checkpoints = @(Get-CheckpointInfo)
    if ($checkpoints.Count -gt 0) {
        Write-Host ""
        Write-Host "Checkpoints:" -ForegroundColor DarkCyan
        foreach ($file in $checkpoints) {
            $age = [int]((Get-Date) - $file.LastWriteTime).TotalSeconds
            Write-Host ("  {0,-28} {1,8:N0} bytes  age {2}s" -f $file.Name, $file.Length, $age)
        }
    }

    Write-Host ""
    Write-Host "Last log lines:" -ForegroundColor DarkCyan
    Get-Content $Log -Tail 8

    Write-Host ""
    Write-Host "This view is live if Log age stays small. Stop viewer: Ctrl+C. Training keeps running." -ForegroundColor DarkGray
    Start-Sleep -Seconds $RefreshSeconds
}
