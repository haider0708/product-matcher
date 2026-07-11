param(
    [string]$Root = ".",
    [string]$PythonExe = "python",
    [string]$EmbeddingModel = "intfloat/multilingual-e5-small",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$EmbeddingDevice = "auto",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Invoke-Logged {
    param([string]$Label, [scriptblock]$Command)
    Write-Host "==> $Label"
    if ($DryRun) {
        Write-Host "[DryRun] $Command"
        return
    }
    & $Command
}

Set-Location -LiteralPath $Root

Invoke-Logged "Install complete Python dependencies" {
    & $PythonExe -m pip install -r requirements.txt
}

if (-not $env:AZURE_OPENAI_API_KEY) {
    Write-Warning "AZURE_OPENAI_API_KEY is not set. AI runs will fail until it is configured."
}
if (-not ($env:AIPILOT_OPENAI_BASE_URL -or $env:AZURE_OPENAI_ENDPOINT -or $env:AZURE_RESOURCE_NAME)) {
    Write-Warning "Set AIPILOT_OPENAI_BASE_URL, AZURE_OPENAI_ENDPOINT, or AZURE_RESOURCE_NAME before AI runs."
}

Invoke-Logged "Download and verify embedding model" {
    & $PythonExe -c "from product_matcher.embeddings import download_embedding_model; download_embedding_model('$EmbeddingModel', device='$EmbeddingDevice')"
}

Write-Host "Setup complete."
