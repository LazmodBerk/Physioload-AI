param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $ProjectRoot ".venv"

$Directories = @(
    "data/raw/fit3d", "data/raw/human36m", "data/raw/mpi_inf_3dhp", "data/raw/other",
    "data/metadata/v1", "data/interim/v1", "data/processed/v1", "data/splits/v1",
    "models/checkpoints/v1", "models/calibrators/v1",
    "outputs/predictions/v1", "outputs/metrics/v1", "outputs/figures/v1", "outputs/reports/v1",
    "outputs/logs/v1", "outputs/figures/v1/reference_review"
)
foreach ($Directory in $Directories) {
    New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot $Directory) | Out-Null
}

if (-not (Test-Path (Join-Path $VenvDir "Scripts/python.exe"))) {
    py -3.13 -m venv $VenvDir
}

$Python = Join-Path $VenvDir "Scripts/python.exe"
if (-not $SkipInstall) {
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
    & $Python -m pip install -e $ProjectRoot
    & $Python -m ipykernel install --user --name physioload --display-name "Python (physioload)"
}

Write-Host "PhysioLoad environment is ready."
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1"

