# Product Matcher

Local product matching platform for Mytek, Spacenet, and Tunisianet catalog data.

## Complete Production Run

Use the PowerShell scripts from the project root:

```powershell
.\scripts\setup_real_pipeline.ps1
.\scripts\run_full_pipeline.ps1
.\scripts\open_review_app.ps1
```

The complete run uses:

- real local embeddings with `sentence-transformers`
- `intfloat/multilingual-e5-small` by default
- Azure AI adjudication over all manual-review pairs
- strict exact-match promotion rules
- a local product-card review app

## Equivalent Python Command

```powershell
python run_product_matcher.py --root . --build-embeddings --use-embeddings --use-ai --ai-mode adjudicate --max-ai-pairs all
```

Useful embedding controls:

```powershell
python run_product_matcher.py --root . --download-embedding-model --embedding-device cpu
python run_product_matcher.py --root . --use-embeddings --embedding-top-k 5 --embedding-min-similarity 0.74
```

## Azure Environment

Set these before AI runs:

```powershell
$env:AZURE_OPENAI_API_KEY = "..."
$env:AIPILOT_OPENAI_BASE_URL = "https://..."
```

`AZURE_OPENAI_ENDPOINT` or `AZURE_RESOURCE_NAME` can be used instead of `AIPILOT_OPENAI_BASE_URL`. `AZURE_OPENAI_DEPLOYMENTS_JSON` can override the default deployment list.

## Review App

Launch the browser review workspace:

```powershell
.\scripts\open_review_app.ps1
```

The app shows side-by-side product cards, filters, AI recommendation, evidence, conflicts, product specs, product links, reviewer/reason fields, and label actions:

- Accept exact match
- Reject
- Same family only
- Skip
- Needs research

## Outputs

- `product_clusters.json`: exact sellable-product clusters.
- `product_families.json`: broader product-family clusters.
- `manual_review_queue.json`: deterministic review queue.
- `manual_review_queue_ai.json`: Azure AI enriched review queue.
- `model_benchmark_results.json`: Azure deployment benchmark result.
- `matcher_state.sqlite`: local runs, labels, snapshots, and AI cache.
- `manual_labels.jsonl` and `manual_labels.csv`: audit exports.
- `run_quality_dashboard.html`: run-quality dashboard.

## Pipeline

1. Load and dedupe the three shop JSON files by product URL.
2. Normalize titles, brands, SKU values, categories, prices, and extracted specs.
3. Apply human labels from SQLite before scoring.
4. Build or reuse real local sentence-transformer embeddings.
5. Generate deterministic candidates plus embedding-neighbor candidates.
6. Score candidates with strict deterministic conflict checks.
7. Benchmark Azure deployments and select the fastest passing model.
8. Ask Azure AI to adjudicate review pairs with structured output.
9. Promote only safe high-confidence exact matches; same-family AI links stay out of exact clusters.
10. Export JSON artifacts, labels, and the dashboard.

## Safety Defaults

Deterministic runs remain offline if AI and embeddings are not requested:

```powershell
python run_product_matcher.py --root .
```

Embedding runs require the real embedding dependencies and fail loudly if they are missing. AI exact promotion remains strict: hard conflicts and variant conflicts block exact cluster promotion.
