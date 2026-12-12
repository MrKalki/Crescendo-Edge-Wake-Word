param(
    [string]$Bind = "0.0.0.0",
    [int]$Port = 8765,
    [string]$Model = "small.en",
    [ValidateSet("auto", "cuda", "cpu")][string]$Device = "auto",
    [string]$ComputeType = "default",
    [string]$Language = "en",
    [string]$SessionLabel = "wifi_live",
    [switch]$NoAsr,
    [switch]$SaveAudio
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".wifi_asr_venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Wi-Fi ASR environment is missing. Run .\SETUP_WIFI_ASR.ps1 first."
}
$Arguments = @(
    (Join-Path $Root "tools\crescendo_wifi_asr_server.py"),
    "--bind", $Bind, "--port", "$Port", "--model", $Model,
    "--device", $Device, "--compute-type", $ComputeType,
    "--language", $Language, "--session-label", $SessionLabel
)
if ($NoAsr) { $Arguments += "--no-asr" }
if ($SaveAudio) { $Arguments += "--save-audio" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "CRESCENDO Wi-Fi ASR endpoint failed." }
