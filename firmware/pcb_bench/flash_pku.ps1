# Build + flash the PCB firmware to the XIAO ESP32-S3 Sense and open the monitor.
# Finds ESP-IDF and the monitor's Python by itself: local_paths.ps1 (from
# setup_windows.ps1), else C:\esp\..., the repo's .venv, then the lab PC's I:\ paths.
# Any path can also be given as a flag.
#
#   -Dataset pku_ablation          all 5 ablation models, boards 0-9 (live/prints/pku_ablation)
#   -Dataset pku_ablation -Phone   same, but iPhone over Wi-Fi; the OV3660 is off
#   -Dataset pku_full              the ablation build plus the phone page's FULL-BOARD
#                                  comparison (always the phone build; FULL_BOARD.md)
#   -Dataset pku_demo              the color demo (default)
#   -Dataset pku | deeppcb         stored-image benchmark builds
#   -BuildOnly                     compile only, no board needed
#   -Port COM5                     pick the serial port (default: auto)
#
# Usage (from this folder):  .\flash_pku.ps1 -Dataset pku_ablation -Phone
param([string]$Port = "",
      [ValidateSet("pku_demo","pku","deeppcb","pku_ablation","pku_full")][string]$Dataset = "pku_demo",
      [switch]$NoMonitor, [switch]$BuildOnly, [switch]$Phone,
      [string]$IdfPath = "",
      [string]$IdfTools = "",
      [string]$IdfPython = "",
      [string]$MonitorPython = "")

# Paths saved by setup_windows.ps1 on this machine (flags given on the command line win).
$localPaths = Join-Path $PSScriptRoot "local_paths.ps1"
if (Test-Path $localPaths) {
    $given = @{} + $PSBoundParameters
    . $localPaths
    foreach ($k in "IdfPath", "IdfTools", "IdfPython", "MonitorPython") {
        if ($given.ContainsKey($k)) { Set-Variable -Name $k -Value $given[$k] }
    }
}

# Anything still unset: the setup_windows.ps1 install (C:\esp\esp-idf-v5.4.2) if
# this PC has it, else the lab PC's install. The monitor uses the repo's .venv first.
$repoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
$setupIdf = Test-Path "C:\esp\esp-idf-v5.4.2\export.ps1"
if (-not $IdfPath)  { $IdfPath  = if ($setupIdf) { "C:\esp\esp-idf-v5.4.2" } else { "C:\esp\esp-idf" } }
if (-not $IdfTools) { $IdfTools = if ($setupIdf) { "C:\esp\tools" } else { "I:\esp-tools" } }
if (-not $IdfPython) {
    $IdfPython = "I:\esp-tools\python_env\idf5.4_py3.12_env\Scripts\python.exe"
    if ($setupIdf -or -not (Test-Path $IdfPython)) {
        $IdfPython = Get-ChildItem "$IdfTools\python_env" -Filter python.exe -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -like "*idf5.4*\Scripts\python.exe" } | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $IdfPython) { Write-Error "ESP-IDF Python not found under $IdfTools\python_env. Run setup_windows.ps1 or pass -IdfPython."; exit 1 }
}
if (-not $MonitorPython) {
    $MonitorPython = "I:\ECE590D\.venv-export\Scripts\python.exe"
    if (Test-Path "$repoRoot\.venv\Scripts\python.exe") { $MonitorPython = "$repoRoot\.venv\Scripts\python.exe" }
}
Write-Host "ESP-IDF: $IdfPath   monitor Python: $MonitorPython"

# Drop any active virtualenv from PATH so ESP-IDF finds its own Python.
if ($env:VIRTUAL_ENV) {
    $venvBin = Join-Path $env:VIRTUAL_ENV "Scripts"
    $env:PATH = ($env:PATH -split ";" | Where-Object { $_ -and ($_ -ne $venvBin) }) -join ";"
    Remove-Item Env:VIRTUAL_ENV
}
$env:IDF_TOOLS_PATH = $IdfTools

# export.ps1 prints progress on stderr; with 'Stop' PowerShell would treat that as a fatal error.
$ErrorActionPreference = "Continue"
. "$IdfPath\export.ps1" 2>&1 | Out-Null
if (-not (Get-Command idf.py -ErrorAction SilentlyContinue)) {
    Write-Error "ESP-IDF did not activate (idf.py not found). Run: $IdfPath\export.ps1"
    exit 1
}

$fw = $PSScriptRoot                                   # firmware/pcb_bench
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
if ($Dataset -eq "pku_full") { $Phone = $true }   # the full-board page is phone-only
$build = "build_$Dataset"
$phoneArg = "-DPCB_PHONE=0"
if ($Phone) { $build = "build_${Dataset}_phone"; $phoneArg = "-DPCB_PHONE=1" }
$action = if ($BuildOnly) { "build" } else { "flash" }
$portArgs = @(); if ($Port) { $portArgs = @("-p", $Port) }

# Run idf.py with ESP-IDF's own Python, whatever is first on PATH.
Push-Location $fw
& $IdfPython "$IdfPath\tools\idf.py" -B $build "-DPCB_DATASET=$Dataset" $phoneArg @portArgs $action
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Write-Error "idf.py $action failed (exit $code)"; exit $code }
if ($BuildOnly -or $NoMonitor) { exit 0 }

Push-Location $repo
$mon = @("firmware\tools\monitor.py"); if ($Port) { $mon += $Port }
& $MonitorPython @mon
Pop-Location
