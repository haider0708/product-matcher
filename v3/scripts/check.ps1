# Full quality gate: lint + format check + types + tests with coverage.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"

Write-Host "== ruff lint ==" -ForegroundColor Cyan
& $python -m ruff check matcher tests
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "== ruff format check ==" -ForegroundColor Cyan
& $python -m ruff format --check matcher tests
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "== mypy ==" -ForegroundColor Cyan
& $python -m mypy matcher
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "== pytest + coverage ==" -ForegroundColor Cyan
& $python -m pytest tests -q --cov=matcher --cov-report=term-missing:skip-covered
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "All checks passed." -ForegroundColor Green
