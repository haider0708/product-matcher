# Product Matcher v3 Pro - one-time setup (Windows, GPU path)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
}
& .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

# CUDA torch 2.6+ required by transformers/safetensors model loading
pip install torch --index-url https://download.pytorch.org/whl/cu126

# All runtime + dev dependencies (nothing optional)
pip install -e ".[dev]"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "`nCreated .env - put your ANTHROPIC_FOUNDRY_API_KEY inside it." -ForegroundColor Yellow
}

Write-Host "`nSetup complete. Verify with: matcher doctor" -ForegroundColor Green
