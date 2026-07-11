param(
    [string]$PythonExe = "python",
    [string]$EmbeddingModel = "intfloat/multilingual-e5-small",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$EmbeddingDevice = "auto",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$commands = @(
    @("-m", "pip", "install", "-r", "requirements.txt"),
    @("-c", "from product_matcher.embeddings import download_embedding_model; download_embedding_model('$EmbeddingModel', device='$EmbeddingDevice')")
)

foreach ($cmd in $commands) {
    Write-Host "==> $PythonExe $($cmd -join ' ')"
    if (-not $DryRun) {
        & $PythonExe @cmd
    }
}

if (-not $env:AZURE_OPENAI_API_KEY) {
    Write-Warning "AZURE_OPENAI_API_KEY is not set. Set it before maximum AI runs."
}
if (-not ($env:AIPILOT_OPENAI_BASE_URL -or $env:AZURE_OPENAI_ENDPOINT -or $env:AZURE_RESOURCE_NAME)) {
    Write-Warning "Set AIPILOT_OPENAI_BASE_URL, AZURE_OPENAI_ENDPOINT, or AZURE_RESOURCE_NAME before AI runs."
}
