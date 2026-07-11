param(
    [string]$Root = ".",
    [string]$PythonExe = "python",
    [string]$EmbeddingModel = "intfloat/multilingual-e5-small",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$EmbeddingDevice = "auto",
    [int]$EmbeddingBatchSize = 64,
    [int]$EmbeddingTopK = 3,
    [double]$EmbeddingMinSimilarity = 0.78,
    [int]$AiConcurrency = 6,
    [switch]$FullRefresh,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$argsList = @(
    "run_product_matcher.py",
    "--root", $Root,
    "--build-embeddings",
    "--use-embeddings",
    "--embedding-model", $EmbeddingModel,
    "--embedding-device", $EmbeddingDevice,
    "--embedding-batch-size", "$EmbeddingBatchSize",
    "--embedding-top-k", "$EmbeddingTopK",
    "--embedding-min-similarity", "$EmbeddingMinSimilarity",
    "--benchmark-ai",
    "--use-ai",
    "--ai-mode", "adjudicate",
    "--max-ai-pairs", "all",
    "--ai-concurrency", "$AiConcurrency"
)

if ($FullRefresh) {
    $argsList += "--full-refresh"
}

Write-Host "==> Run full product matching pipeline"
Write-Host "$PythonExe $($argsList -join ' ')"
if (-not $DryRun) {
    & $PythonExe @argsList
}
