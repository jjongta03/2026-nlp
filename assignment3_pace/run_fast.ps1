param([int]$Seed = -1)
$ErrorActionPreference = 'Stop'
$taskPython = Join-Path $PSScriptRoot '../assignment1/.venv/Scripts/python.exe'
Push-Location $PSScriptRoot
try {
    if ($Seed -ge 0) { & $taskPython launch.py --seed $Seed }
    else { & $taskPython launch.py }
} finally { Pop-Location }
