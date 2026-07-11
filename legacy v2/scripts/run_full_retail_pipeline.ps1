param(
    [string]$InputRoot = "ALL DATA\merged_data_new\retail",
    [string]$OutputRoot = ".",
    [string]$PythonExe = "python",
    [string]$EmbeddingModel = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$EmbeddingDevice = "auto",
    [int]$EmbeddingBatchSize = 32,
    [int]$EmbeddingTopK = 8,
    [double]$EmbeddingMinSimilarity = 0.72,
    [int]$TorchThreads = 12,
    [int]$AiConcurrency = 16,
    [int]$AiBatchSize = 12,
    [int]$MaxBucketSize = 220,
    [int]$MaxCandidatePairs = 80000,
    [switch]$FullRefresh,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$env:PRODUCT_MATCHER_TORCH_THREADS = "$TorchThreads"

function Format-CommandLine {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $quoted = $Arguments | ForEach-Object {
        if ($_ -match "\s") {
            "'" + ($_ -replace "'", "''") + "'"
        } else {
            $_
        }
    }
    return "$Executable $($quoted -join ' ')"
}

$doctorArgsList = @(
    "-m", "product_matcher.cli",
    "doctor",
    "--input-root", $InputRoot,
    "--use-ai",
    "--use-embeddings",
    "--ann-backends", "faiss,hnsw,sklearn",
    "--embedding-model", $EmbeddingModel,
    "--embedding-device", $EmbeddingDevice
)

$argsList = @(
    "-m", "product_matcher.cli",
    "run",
    "--input-root", $InputRoot,
    "--output-root", $OutputRoot,
    "--build-embeddings",
    "--use-embeddings",
    "--embedding-model", $EmbeddingModel,
    "--embedding-device", $EmbeddingDevice,
    "--embedding-batch-size", "$EmbeddingBatchSize",
    "--embedding-top-k", "$EmbeddingTopK",
    "--embedding-min-similarity", "$EmbeddingMinSimilarity",
    "--use-ai",
    "--benchmark-ai",
    "--ai-mode", "adjudicate",
    "--ai-concurrency", "$AiConcurrency",
    "--ai-batch-size", "$AiBatchSize",
    "--max-ai-pairs", "all",
    "--max-bucket-size", "$MaxBucketSize",
    "--max-candidate-pairs", "$MaxCandidatePairs",
    "--recall-mode", "exhaustive",
    "--retrievers", "identifiers,title,lsh,embeddings",
    "--ann-backends", "faiss,hnsw,sklearn",
    "--resume-run",
    "--audit-clusters",
    "--export-candidates"
)

if ($FullRefresh) {
    $argsList += "--full-refresh"
}

Write-Host "==> Full retail product matching pipeline"
Write-Host "==> Preflight"
Write-Host (Format-CommandLine -Executable $PythonExe -Arguments $doctorArgsList)
Write-Host (Format-CommandLine -Executable $PythonExe -Arguments $argsList)
if (-not $DryRun) {
    & $PythonExe @doctorArgsList
    & $PythonExe @argsList
}
