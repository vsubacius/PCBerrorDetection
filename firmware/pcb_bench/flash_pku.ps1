# Build + flash the PCB firmware to the XIAO ESP32-S3 Sense and open the monitor.
# Repo copy of the script used on the lab PC. On another machine, set the four
# paths below (or pass them as parameters) to your ESP-IDF 5.4 install.
#
#   -Dataset pku_ablation          all 5 ablation models, boards 0-9 (live/prints/pku_ablation)
#   -Dataset pku_ablation -Phone   same, but iPhone over Wi-Fi; the OV3660 is off
#   -Dataset pku_demo              the color demo (default)
#   -Dataset pku | deeppcb         stored-image benchmark builds
#   -BuildOnly                     compile only, no board needed
#   -Port COM5                     pick the serial port (default: auto)
#
# Usage (from this folder):  .\flash_pku.ps1 -Dataset pku_ablation -Phone
param([string]$Port = "",
      [ValidateSet("pku_demo","pku","deeppcb","pku_ablation")][string]$Dataset = "pku_demo",
      [switch]$NoMonitor, [switch]$BuildOnly, [switch]$Phone,
      [string]$IdfPath = "C:\esp\esp-idf",
      [string]$IdfTools = "I:\esp-tools",
      [string]$IdfPython = "I:\esp-tools\python_env\idf5.4_py3.12_env\Scripts\python.exe",
      [string]$MonitorPython = "I:\ECE590D\.venv-export\Scripts\python.exe")

# Paths saved by setup_windows.ps1 on this machine (flags given on the command line win).
$localPaths = Join-Path $PSScriptRoot "local_paths.ps1"
if (Test-Path $localPaths) {
    $given = @{} + $PSBoundParameters
    . $localPaths
    foreach ($k in "IdfPath", "IdfTools", "IdfPython", "MonitorPython") {
        if ($given.ContainsKey($k)) { Set-Variable -Name $k -Value $given[$k] }
    }
}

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
