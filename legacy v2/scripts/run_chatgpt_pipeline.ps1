# Run the full retail pipeline using the direct OpenAI (ChatGPT) API.
# Set your OpenAI API key via the parameter or the OPENAI_API_KEY environment variable.
#
# Usage:
#   $env:OPENAI_API_KEY = "sk-..."
#   .\scripts\run_chatgpt_pipeline.ps1
#   .\scripts\run_chatgpt_pipeline.ps1 -Model "gpt-4o" -Concurrency 8

param(
    [string]$Model = "gpt-4o",
    [string]$ApiKey = $env:OPENAI_API_KEY,
    [int]$Concurrency = 8,
    [int]$BatchSize = 4
)

if (-not $ApiKey) {
    Write-Error "OpenAI API key is required. Set it via -ApiKey or the OPENAI_API_KEY environment variable."
    exit 1
}

$env:OPENAI_API_KEY = $ApiKey
$env:OPENAI_MODEL = $Model

Write-Host "Running retail pipeline with OpenAI model: $Model" -ForegroundColor Cyan
Write-Host "AI concurrency: $Concurrency" -ForegroundColor Cyan

product-matcher run `
    --input-root "ALL DATA\merged_data_new\retail" `
    --ai-provider openai `
    --use-ai `
    --ai-mode adjudicate `
    --build-embeddings `
    --use-embeddings `
    --embedding-model "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" `
    --max-ai-pairs all `
    --ai-concurrency $Concurrency `
    --ai-batch-size $BatchSize `
    --embedding-batch-size 32 `
    --embedding-top-k 8 `
    --embedding-min-similarity 0.72 `
    --max-bucket-size 220 `
    --max-candidate-pairs 80000 `
    --recall-mode exhaustive `
    --retrievers identifiers,title,lsh,embeddings `
    --ann-backends faiss,hnsw,sklearn `
    --resume-run `
    --audit-clusters `
    --export-candidates
