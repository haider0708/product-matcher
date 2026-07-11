# Professional Retail Product Matcher

Local retail product matching platform for all shops under `ALL DATA/merged_data_new/retail`.

The active project is in the root package `product_matcher`. The archived 3-shop version remains untouched in `legacy/`.

## What It Does

- Scans every retail shop folder dynamically.
- Merges duplicate product URLs without losing richer fields.
- Repairs noisy text, rescues missing titles from URL slugs, and filters non-product rows.
- Matches without category blocking.
- Scores shop-specific SKU reliability so polluted SKU fields cannot create bad exact matches.
- Uses real local sentence-transformer embeddings for candidate discovery, with multi-view product text. The production scripts use `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` because it is much faster on this CPU-only Python environment.
- Uses Azure AI to benchmark deployments and adjudicate generated candidate pairs at high reasoning effort.
- Saves product profiles, AI pair judgements, embeddings, labels, and run metadata in SQLite so unchanged reruns are cheap.
- Exports exact product clusters, broader product families, related/accessory links, unmatched products, review queues, candidate traces, label backups, and a dashboard.

## Setup

```powershell
.\scripts\setup_pipeline.ps1
```

Required AI environment variables for Azure AI runs:

```powershell
$env:AZURE_OPENAI_API_KEY = "..."
$env:AIPILOT_OPENAI_BASE_URL = "..."
```

`AZURE_OPENAI_ENDPOINT` or `AZURE_RESOURCE_NAME` may be used instead of `AIPILOT_OPENAI_BASE_URL`.

Before a heavy run, check the machine and inputs:

```powershell
product-matcher doctor --input-root "ALL DATA\merged_data_new\retail" --use-ai --use-embeddings --ann-backends faiss,hnsw,sklearn
```

The doctor report verifies shop files, required packages, Azure environment presence, and available ANN backends without printing secret values.
FAISS/HNSW are optional accelerators; if they are not installed, the matcher still runs with the sklearn/nested retrieval backends and reports the missing accelerators as warnings.

## Full Retail Run

```powershell
.\scripts\run_full_retail_pipeline.ps1
```

Equivalent Python command:

```powershell
product-matcher run --input-root "ALL DATA\merged_data_new\retail" --use-ai --ai-mode adjudicate --build-embeddings --use-embeddings --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --max-ai-pairs all
  --benchmark-ai --ai-concurrency 16 --ai-batch-size 12 --embedding-batch-size 32 --embedding-top-k 8 --embedding-min-similarity 0.72
  --max-bucket-size 220 --max-candidate-pairs 80000
  --recall-mode exhaustive --retrievers identifiers,title,lsh,embeddings
  --ann-backends faiss,hnsw,sklearn --resume-run --audit-clusters --export-candidates
```

## Incremental Run

```powershell
.\scripts\run_incremental_retail_pipeline.ps1
```

Equivalent Python command:

```powershell
product-matcher run --input-root "ALL DATA\merged_data_new\retail" --incremental --use-ai --ai-mode adjudicate --use-embeddings --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --max-ai-pairs all
  --benchmark-ai --ai-concurrency 16 --ai-batch-size 12 --embedding-batch-size 32 --embedding-top-k 8 --embedding-min-similarity 0.72
  --max-bucket-size 220 --max-candidate-pairs 80000
  --recall-mode exhaustive --retrievers identifiers,title,lsh,embeddings
  --ann-backends faiss,hnsw,sklearn --resume-run --audit-clusters --export-candidates
```

## Review App

```powershell
.\scripts\open_review_app.ps1
```

The app shows product cards, evidence, conflicts, AI recommendations, specs, product links, and human label actions. Tabs cover manual review, AI reviewed pairs, exact matches, families, related links, unmatched products, and suspicious clusters. JSON remains an export, not the primary review interface.

## Main Outputs

- `canonical_products.json`
- `product_clusters.json`
- `product_families.json`
- `related_products.json`
- `unmatched_products.json`
- `candidate_pairs.jsonl`
- `manual_review_queue.json`
- `manual_review_queue_ai.json`
- `match_run_summary.json`
- `run_quality_dashboard.html`
- `matcher_state.sqlite`
- `manual_labels.jsonl`
- `manual_labels.csv`

## Safety Notes

- Categories are never used as matching gates.
- Embeddings only create candidate pairs; they do not auto-match products alone.
- SKU trust is shop-specific. Dirty SKU shops such as `try_and_buy` and `tunewtec` require corroborating evidence.
- Exact AI promotion is strict: confidence must be at least `0.92` and hard variant conflicts block promotion.
- Exhaustive recall does not mean unsafe merging: weak or ambiguous candidates become family, related, unmatched, or manual-review work instead of exact clusters.
