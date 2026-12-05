# Open the serial monitor for the S3 without rebuilding or reflashing.
# Opening the port resets the board. The monitor writes live/pcb_log.txt, live/results/
# and live/captures/ in the repo root.
# Usage (from this folder):  .\monitor_pku.ps1          # finds the port by itself
#                            .\monitor_pku.ps1 -Port COM5
param([string]$Port = "",
      [string]$MonitorPython = "I:\ECE590D\.venv-export\Scripts\python.exe")
$localPaths = Join-Path $PSScriptRoot "local_paths.ps1"   # from setup_windows.ps1
if ((Test-Path $localPaths) -and -not $PSBoundParameters.ContainsKey("MonitorPython")) {
    . $localPaths
}
Push-Location (Resolve-Path "$PSScriptRoot\..\..").Path
$mon = @("firmware\tools\monitor.py"); if ($Port) { $mon += $Port }
& $MonitorPython @mon
Pop-Location
