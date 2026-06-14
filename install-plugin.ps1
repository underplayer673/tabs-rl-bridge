param(
    [string] $GameDir = 'C:\Program Files (x86)\Totally Accurate Battle Simulator'
)

$ErrorActionPreference = 'Stop'

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-IsAdmin)) {
    $arguments = @(
        '-NoProfile',
        '-ExecutionPolicy', 'Bypass',
        '-File', "`"$PSCommandPath`"",
        '-GameDir', "`"$GameDir`""
    )
    Start-Process -FilePath 'powershell.exe' -ArgumentList $arguments -Verb RunAs
    Write-Host 'Opened UAC admin window. Confirm it to install DLL.'
    exit 0
}

$project = Join-Path $PSScriptRoot 'TabsRlBridge\TabsRlBridge.csproj'
$pluginSource = Join-Path $PSScriptRoot 'TabsRlBridge\bin\Release\net472\TabsRlBridge.dll'
$pluginDirectory = Join-Path $GameDir 'BepInEx\plugins'
$pluginTarget = Join-Path $pluginDirectory 'TabsRlBridge.dll'

dotnet build $project -c Release "-p:GameDir=$GameDir"
if ($LASTEXITCODE -ne 0) {
    throw 'TabsRlBridge build failed.'
}

New-Item -ItemType Directory -Force -Path $pluginDirectory | Out-Null
Copy-Item -LiteralPath $pluginSource -Destination $pluginTarget -Force
Write-Host "Plugin installed: $pluginTarget"
