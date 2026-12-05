# Open the serial monitor for the S3 without rebuilding or reflashing.
# Opening the port resets the board. The monitor writes live/pcb_log.txt, live/results/
# and live/captures/ in the repo root.
# Usage (from this folder):  .\monitor_pku.ps1          # finds the port by itself
#                            .\monitor_pku.ps1 -Port COM5
param([string]$Port = "",
      [string]$MonitorPython = "")
$localPaths = Join-Path $PSScriptRoot "local_paths.ps1"   # from setup_windows.ps1
if ((Test-Path $localPaths) -and -not $PSBoundParameters.ContainsKey("MonitorPython")) {
    . $localPaths
}
$repoRoot = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not $MonitorPython) {
    # The repo's own .venv (python -m venv .venv), else the lab PC's venv.
    foreach ($p in "$repoRoot\.venv\Scripts\python.exe", "I:\ECE590D\.venv-export\Scripts\python.exe") {
        if (Test-Path $p) { $MonitorPython = $p; break }
    }
    if (-not $MonitorPython) { Write-Error "No Python venv found. In the repo run: python -m venv .venv"; exit 1 }
}
Push-Location $repoRoot
$mon = @("firmware\tools\monitor.py"); if ($Port) { $mon += $Port }
& $MonitorPython @mon
Pop-Location
