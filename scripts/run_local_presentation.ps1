# ==============================================================================
# Awaryjne lokalne uruchomienie aplikacji na prezentację ([GRZ-19] Plan B)
# Działa bez dostępu do zewnętrznych API, scrapingu i ponownego treningu modelu.
# Uruchomienie z katalogu głównego repozytorium (PowerShell):
#     .\scripts\run_local_presentation.ps1
# ==============================================================================

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== [GRZ-19] Lokalny tryb prezentacyjny: Gdzie na grzyby? ===" -ForegroundColor Green

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvStreamlit = Join-Path $RepoRoot ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/3] Tworzenie srodowiska wirtualnego .venv..." -ForegroundColor Yellow
    python -m venv .venv
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r requirements.txt
} else {
    Write-Host "[1/3] Wykryto gotowe srodowisko .venv." -ForegroundColor Cyan
}

Write-Host "[2/3] Szybka kontrola artefaktow modelu i danych po restarcie..." -ForegroundColor Cyan
& $VenvPython scripts/verify_deployment_readiness.py

Write-Host "[3/3] Uruchamianie aplikacji pod adresem http://localhost:8501 ..." -ForegroundColor Green
$env:GRZYBY_DATA_ENV = "ml_forecast"
& $VenvStreamlit run app.py --server.port 8501
