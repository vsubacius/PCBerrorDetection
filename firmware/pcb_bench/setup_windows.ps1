# One-time setup of a Windows PC for the PCB firmware (needs Git and Python already).
# Installs ESP-IDF v5.4.2 for the ESP32-S3, a venv for the monitor, and saves the
# paths so flash_pku.ps1 / monitor_pku.ps1 need no flags.
# Run from the repo:  powershell -ExecutionPolicy Bypass -File firmware\pcb_bench\setup_windows.ps1
param([string]$EspRoot = "C:\esp")
$ErrorActionPreference = "Stop"
$fw = Split-Path -Parent $MyInvocation.MyCommand.Path          # firmware\pcb_bench
$repo = (Resolve-Path "$fw\..\..").Path

# Python 3.9-3.13 (3.12 preferred)
$py = $null
foreach ($v in "-3.12", "-3.13", "-3.11", "-3.10", "-3") {
    try { $py = (& py $v -c "import sys; print(sys.executable)" 2>$null) } catch {}
    if ($py) { break }
}
if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue).Source }
if (-not $py) { throw "Python not found" }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git not found" }
Write-Host "Python: $py"

# ESP-IDF v5.4.2 (about 2 GB, 15-30 min)
$IdfPath = "$EspRoot\esp-idf-v5.4.2"
$IdfTools = "$EspRoot\tools"
New-Item -ItemType Directory -Force $EspRoot | Out-Null
if (-not (Test-Path "$IdfPath\export.ps1")) {
    git clone -b v5.4.2 --depth 1 --recursive --shallow-submodules https://github.com/espressif/esp-idf.git $IdfPath
    if ($LASTEXITCODE -ne 0) { throw "ESP-IDF clone failed" }
}
$env:IDF_TOOLS_PATH = $IdfTools
$env:PATH = (Split-Path $py) + ";" + $env:PATH                  # install.ps1 uses the first python
$ErrorActionPreference = "Continue"                             # it writes progress to stderr
& "$IdfPath\install.ps1" esp32s3
$ErrorActionPreference = "Stop"
$IdfPython = Get-ChildItem "$IdfTools\python_env" -Filter python.exe -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -like "*idf5.4*\Scripts\python.exe" } | Select-Object -First 1 -ExpandProperty FullName
if (-not $IdfPython) { throw "ESP-IDF python env not found under $IdfTools\python_env" }

# Venv for the serial monitor and the ablation table
if (-not (Test-Path "$repo\.venv\Scripts\python.exe")) { & $py -m venv "$repo\.venv" }
$MonitorPython = "$repo\.venv\Scripts\python.exe"
& $MonitorPython -m pip install pyserial numpy pillow
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

# Paths for flash_pku.ps1 / monitor_pku.ps1 (not committed)
@"
`$IdfPath = "$IdfPath"
`$IdfTools = "$IdfTools"
`$IdfPython = "$IdfPython"
`$MonitorPython = "$MonitorPython"
"@ | Set-Content -Encoding utf8 "$fw\local_paths.ps1"

$flags = "-IdfPath `"$IdfPath`" -IdfTools `"$IdfTools`" -IdfPython `"$IdfPython`" -MonitorPython `"$MonitorPython`""
$cmds = @"
cd "$fw"
# phone build:
.\flash_pku.ps1 -Dataset pku_ablation -Phone $flags
# OV3660 camera build:
.\flash_pku.ps1 -Dataset pku_ablation $flags
# monitor only:
.\monitor_pku.ps1 -MonitorPython "$MonitorPython"
"@
$cmds | Set-Content -Encoding utf8 "$fw\my_commands.txt"
Write-Host "`nDone. Plug in the XIAO, then run (also saved in $fw\my_commands.txt):`n"
Write-Host $cmds
