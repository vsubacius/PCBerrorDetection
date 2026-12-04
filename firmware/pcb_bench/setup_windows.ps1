# One-time setup of a Windows PC for the PCB defect firmware (XIAO ESP32-S3 Sense).
#
# Installs what is missing and records the paths, so flash_pku.ps1 and
# monitor_pku.ps1 then work with no extra flags:
#   1. Git and Python 3.12 (winget), if not already installed
#   2. ESP-IDF v5.4.2 for the ESP32-S3 in C:\esp (about 2 GB, 15-30 min)
#   3. A Python venv for the serial monitor and the ablation table
#      (pyserial, numpy, pillow)
#   4. This repo, branch pku-deploy (cloned if the script is run on its own)
#   5. firmware\pcb_bench\local_paths.ps1 with the paths above (not committed)
#
# Run in PowerShell (no admin needed unless winget asks):
#   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
# Options: -EspRoot D:\esp   -RepoDir D:\PCBerrorDetection   -SkipIdf
param([string]$EspRoot = "C:\esp",
      [string]$RepoDir = "",
      [string]$Branch = "pku-deploy",
      [switch]$SkipIdf)

$ErrorActionPreference = "Stop"
$IdfVersion = "v5.4.2"
$RepoUrl = "https://github.com/vsubacius/PCBerrorDetection.git"

function Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Refresh-Path {
    $env:PATH = [Environment]::GetEnvironmentVariable("PATH", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("PATH", "User")
}
function Have($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# --- 1. Git and Python 3.12 -------------------------------------------------
Step "Git and Python 3.12"
if (-not (Have git)) {
    Write-Host "Installing Git..."
    winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
    Refresh-Path
}
if (-not (Have git)) { throw "Git is not on PATH. Install it from https://git-scm.com and run this again." }

$py312 = $null
if (Have py) {
    try { $py312 = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch { $py312 = $null }
}
if (-not $py312) {
    Write-Host "Installing Python 3.12..."
    winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
    Refresh-Path
    $py312 = (& py -3.12 -c "import sys; print(sys.executable)")
}
if (-not $py312) { throw "Python 3.12 not found. Install it from https://www.python.org and run this again." }
Write-Host "Python 3.12: $py312"

# --- 2. ESP-IDF -------------------------------------------------------------
$IdfPath = Join-Path $EspRoot "esp-idf-$IdfVersion"
$IdfTools = Join-Path $EspRoot "tools"
if (-not $SkipIdf) {
    Step "ESP-IDF $IdfVersion (ESP32-S3)"
    New-Item -ItemType Directory -Force $EspRoot | Out-Null
    if (-not (Test-Path (Join-Path $IdfPath "export.ps1"))) {
        git clone -b $IdfVersion --depth 1 --recursive --shallow-submodules `
            https://github.com/espressif/esp-idf.git $IdfPath
        if ($LASTEXITCODE -ne 0) { throw "git clone of ESP-IDF failed" }
    } else {
        Write-Host "already there: $IdfPath"
    }
    $env:IDF_TOOLS_PATH = $IdfTools
    # install.ps1 uses the first python on PATH: make it 3.12.
    $env:PATH = (Split-Path $py312) + ";" + $env:PATH
    $ErrorActionPreference = "Continue"   # install.ps1 writes progress to stderr
    & (Join-Path $IdfPath "install.ps1") esp32s3
    $ErrorActionPreference = "Stop"
}
$IdfPython = Get-ChildItem -Path (Join-Path $IdfTools "python_env") -Filter python.exe -Recurse `
                 -ErrorAction SilentlyContinue | Where-Object { $_.FullName -like "*idf5.4*\Scripts\python.exe" } |
             Select-Object -First 1 -ExpandProperty FullName
if (-not $IdfPython) { throw "ESP-IDF's Python env was not found under $IdfTools\python_env (did install.ps1 fail?)" }
Write-Host "ESP-IDF python: $IdfPython"

# --- 3. The repo ------------------------------------------------------------
Step "Repo ($Branch)"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$inRepo = Test-Path (Join-Path $here "..\..\firmware\pcb_bench\main\main.cpp")
if ($inRepo -and -not $RepoDir) {
    $RepoDir = (Resolve-Path (Join-Path $here "..\..")).Path
    Write-Host "using this copy: $RepoDir"
} else {
    if (-not $RepoDir) { $RepoDir = Join-Path $HOME "PCBerrorDetection" }
    if (-not (Test-Path (Join-Path $RepoDir ".git"))) {
        git clone -b $Branch $RepoUrl $RepoDir
        if ($LASTEXITCODE -ne 0) { throw "git clone of the repo failed" }
    } else {
        Write-Host "already there: $RepoDir"
    }
}

# --- 4. Monitor venv --------------------------------------------------------
Step "Python venv for the monitor"
$Venv = Join-Path $RepoDir ".venv"
if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    & $py312 -m venv $Venv
}
$MonitorPython = Join-Path $Venv "Scripts\python.exe"
& $MonitorPython -m pip install --upgrade pip
& $MonitorPython -m pip install pyserial numpy pillow
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

# --- 5. Record the paths ----------------------------------------------------
Step "Saving paths"
$local = Join-Path $RepoDir "firmware\pcb_bench\local_paths.ps1"
@"
# Written by setup_windows.ps1 on $(Get-Date -Format "yyyy-MM-dd HH:mm"). Read by flash_pku.ps1 and
# monitor_pku.ps1. Machine-specific: not committed.
`$IdfPath = "$IdfPath"
`$IdfTools = "$IdfTools"
`$IdfPython = "$IdfPython"
`$MonitorPython = "$MonitorPython"
"@ | Set-Content -Encoding utf8 $local
Write-Host "wrote $local"

Step "Done"
Write-Host @"
Plug in the XIAO ESP32-S3 (USB-C data cable), then from $RepoDir\firmware\pcb_bench :

  .\flash_pku.ps1 -Dataset pku_ablation -Phone     # phone build (iPhone over Wi-Fi)
  .\flash_pku.ps1 -Dataset pku_ablation            # OV3660 camera build
  .\monitor_pku.ps1                                # monitor only

The first build downloads the board's components and takes a few minutes.
See LIVE_DEMO.md for the test protocol.
"@
