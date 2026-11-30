<#
.SYNOPSIS
  Download and install CoppeliaSim Edu (needed for Lab 4 V-REP scenes).

.DESCRIPTION
  Installs CoppeliaSim Edu V4.10.0, enables the legacy remote API on port 19999,
  and refreshes Lab4/remoteApi.dll for 64-bit Python.

  Run from PowerShell (can be non-admin if you pass -InstallDir under your user profile):

    powershell -ExecutionPolicy Bypass -File .\install_coppeliasim.ps1

.PARAMETER InstallDir
  Target folder. Default: C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu
  (requires elevation). For a user-local install:

    .\install_coppeliasim.ps1 -InstallDir "$env:LOCALAPPDATA\CoppeliaSimEdu"
#>
[CmdletBinding()]
param(
    [string]$InstallDir = "C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu",
    [string]$Version = "V4_10_0_rev0",
    [switch]$SkipLaunchHint
)

$ErrorActionPreference = "Stop"
$Url = "https://downloads.coppeliarobotics.com/$Version/CoppeliaSim_Edu_${Version}_Setup.exe"
$DownloadDir = Join-Path $env:USERPROFILE "Downloads\CoppeliaSim"
$Setup = Join-Path $DownloadDir "CoppeliaSim_Edu_${Version}_Setup.exe"
$ProjectRoot = $PSScriptRoot
$LabDirs = @(
    (Join-Path $ProjectRoot "Lab4"),
    (Join-Path $ProjectRoot "lab4_solution")
)

Write-Host "==> CoppeliaSim Edu installer"
Write-Host "    URL:  $Url"
Write-Host "    Dest: $InstallDir"

New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null

if (-not (Test-Path $Setup) -or (Get-Item $Setup).Length -lt 1MB) {
    Write-Host "==> Downloading (≈238 MB)..."
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri $Url -OutFile $Setup -TimeoutSec 600
} else {
    Write-Host "==> Using cached installer: $Setup"
}

Get-Item $Setup | Select-Object FullName, Length | Format-List

$exePath = Join-Path $InstallDir "coppeliaSim.exe"
if (Test-Path $exePath) {
    Write-Host "==> CoppeliaSim already present at $InstallDir"
} else {
    Write-Host "==> Installing (silent)..."
    $args = @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/SP-",
        "/DIR=`"$InstallDir`""
    )
    $p = Start-Process -FilePath $Setup -ArgumentList $args -PassThru -Wait
    if ($p.ExitCode -ne 0) {
        throw "Installer exited with code $($p.ExitCode). Try running PowerShell as Administrator, or pass -InstallDir under your user profile."
    }
    if (-not (Test-Path $exePath)) {
        throw "Install finished but coppeliaSim.exe was not found in $InstallDir"
    }
    Write-Host "==> Installed OK"
}

# Legacy remote API on 19999 (lab clients) + 19997 (default)
$cfg = Join-Path $InstallDir "remoteApiConnections.txt"
@"
// Continuous legacy remote API servers (started with CoppeliaSim)
portIndex1_port             = 19997
portIndex1_debug            = false
portIndex1_syncSimTrigger   = true

portIndex2_port             = 19999
portIndex2_debug            = false
portIndex2_syncSimTrigger   = false
"@ | Set-Content -Path $cfg -Encoding ASCII
Write-Host "==> Wrote $cfg"

# Refresh 64-bit remoteApi.dll used by the lab Python clients
$dll = Get-ChildItem (Join-Path $InstallDir "programming\legacyRemoteApi\remoteApiBindings") -Recurse -Filter "remoteApi.dll" |
    Where-Object { $_.FullName -match "Windows" } |
    Select-Object -First 1
if ($dll) {
    foreach ($dir in $LabDirs) {
        if (-not (Test-Path $dir)) { continue }
        $target = Join-Path $dir "remoteApi.dll"
        if (Test-Path $target) {
            Copy-Item $target (Join-Path $dir "remoteApi.dll.bak_lab") -Force
        }
        Copy-Item $dll.FullName $target -Force
        Write-Host "==> Updated $target"
    }
} else {
    Write-Warning "Could not find CoppeliaSim remoteApi.dll – keep the lab copy if Python can load it."
}

Write-Host ""
Write-Host "Done. CoppeliaSim: $exePath"
if (-not $SkipLaunchHint) {
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1) Start CoppeliaSim and open a scene, OR run the exercise commands below."
    Write-Host "  2) Exercise 1:"
    Write-Host "       cd `"$ProjectRoot\Lab4`""
    Write-Host "       Start-Process `"$exePath`" `"$ProjectRoot\car_and_building.ttt`""
    Write-Host "       python exercise1_stop.py"
    Write-Host "  3) Exercise 2:"
    Write-Host "       cd `"$ProjectRoot\Lab4`""
    Write-Host "       Start-Process `"$exePath`" `"$ProjectRoot\Lab4\parking_tank.ttt`""
    Write-Host "       python exercise2_park.py"
}
