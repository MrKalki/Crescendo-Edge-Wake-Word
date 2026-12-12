param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".wifi_asr_venv"
$Python = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($Launcher) { & py -3.12 -m venv $Venv }
    if (-not (Test-Path $Python)) {
        $SystemPython = Get-Command python -ErrorAction SilentlyContinue
        if (-not $SystemPython) { throw "Python was not found." }
        & python -m venv $Venv
    }
}
if (-not (Test-Path $Python)) { throw "Could not create the Wi-Fi ASR environment." }
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip setup failed." }
& $Python -m pip install --upgrade -r (Join-Path $Root "requirements-wifi-asr.txt")
if ($LASTEXITCODE -ne 0) { throw "Wi-Fi ASR dependency installation failed." }
Write-Host "CRESCENDO laptop ASR endpoint installed."
