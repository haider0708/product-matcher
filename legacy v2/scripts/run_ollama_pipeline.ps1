# Run the full retail pipeline using a local Ollama model for AI adjudication.
# Make sure Ollama is running and the model is pulled before executing this script.
#
# Usage:
#   .\scripts\run_ollama_pipeline.ps1
#   .\scripts\run_ollama_pipeline.ps1 -Model "mistral" -OllamaUrl "http://localhost:11434/v1"
#
# Pull a model first (example):
#   ollama pull llama3.1
#   ollama pull mistral
#   ollama pull gemma3

param(
    [string]$Model = "llama3.1",
    [string]$OllamaUrl = "http://localhost:11434/v1",
    [int]$Concurrency = 4,
    [int]$BatchSize = 1
)

$env:OLLAMA_MODEL = $Model
$env:OLLAMA_BASE_URL = $OllamaUrl

Write-Host "Running retail pipeline with Ollama model: $Model" -ForegroundColor Cyan
Write-Host "Ollama URL: $OllamaUrl" -ForegroundColor Cyan
Write-Host "AI concurrency: $Concurrency" -ForegroundColor Cyan

product-matcher run `
    --input-root "ALL DATA\merged_data_new\retail" `
    --ai-provider ollama `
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
