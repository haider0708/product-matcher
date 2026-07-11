# Product Matcher v3 Pro

Exhaustive-recall cross-shop product matching for 58 Tunisian retail shops.
Professional upgrade: **bge-m3** embeddings, **faiss** ANN, **GPU cross-encoder reranker**,
**LightGBM** pair classifier, **parquet** artifacts, **DuckDB** analytics, paginated review UI,
and tiered LLM adjudication with a hard $20 budget cap.

## Pipeline

```
58 shop JSONs
  -> Ingest / clean / normalize
  -> bge-m3 GPU embeddings + faiss global kNN + BM25
  -> Hybrid candidates (cached as parquet)
  -> Rule scoring
       | confident ------------------------> Clusters
       | ambiguous -> GPU reranker (bge-reranker-v2-m3)
            | high -----------------------> Clusters
            | low ------------------------> Reject
            | middle -> LightGBM classifier
                 | confident --------------> Clusters
                 | uncertain -> LLM tiers -> Review UI
  -> Recall audit sweeps (fixpoint)
  -> JSON + Parquet outputs + HTML report + eval metrics
```

The recall sweep is the safety net: after clustering, every unmatched product's
strongest cross-shop embedding neighbors are re-checked until fixpoint.

## Setup (Windows, GPU)

```powershell
cd v3
.\scripts\setup.ps1        # venv + CUDA torch 2.6+ + all deps + .env template
# put your OPENCODE_API_KEY in v3\.env
.\.venv\Scripts\Activate.ps1
matcher doctor             # verify data, GPU, deps, API key, Zen + Go model tiers
```

**First run is slow** (~40 min for embeddings on 166K products) because it downloads
`BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` and encodes everything. Reruns with
unchanged data skip ingest + candidates (~25 min saved) via parquet/SQLite caches.

## Run

```powershell
matcher run                            # full 58-shop run
matcher run --shops tunisianet,mytek,zoom --limit 400   # smoke run
matcher run --no-ai                    # rules + reranker + classifier only
matcher run --fresh                    # ignore cached stage artifacts
matcher run --budget 20                # paid spend cap (default $20)
matcher eval                           # precision/recall per layer (golden set)
matcher benchmark-ai                   # live tier validation before a big run
```

## AI tiers (strict order, $20 hard cap)

Per [OpenCode Go](https://opencode.ai/docs/go/) and [OpenCode Zen](https://opencode.ai/docs/zen/) docs:

| Order | Tier | Models | Notes |
|------:|------|--------|-------|
| 1 | **go** | `deepseek-v4-flash`, `mimo-v2.5` | Go subscription quota via `zen/go/v1`. ~$12/5h, $30/week, $60/month |
| 2 | **free** | `deepseek-v4-flash-free`, `mimo-v2.5-free`, `nemotron-3-ultra-free`, `north-mini-code-free`, `big-pickle` | Zen $0 models |
| 3 | **go_paid** | `deepseek-v4-flash` | Go endpoint beyond quota (needs "Use balance" in console) |
| 4 | **paid** | `deepseek-v4-flash`, `qwen3.5-plus`, `minimax-m2.7` | Zen pay-per-token, cheapest first |

429s trigger per-model cooldown + reroute. Repeated failures trip a circuit breaker.
Judgements are cached by pair-content hash. When the $20 budget is exhausted, remaining
pairs go to human review.

**Before your first live run:** disable Zen auto-reload or set a $20 monthly workspace
limit in the OpenCode console so the console cannot charge beyond your budget.

## Review UI v2

```powershell
matcher review    # http://127.0.0.1:8090
```

Paginated SQLite-backed queue (no 101 MB JSON load), server-side filters
(shop / reason / confidence band / labeled), cluster browser with split action,
stats panel. Keyboard: **A** match · **F** family · **R** reject · **S** skip.

## Outputs (`v3/output/run_<timestamp>/`, mirrored to `output/latest/`)

- `matched_products.json`, `product_families.json`, `related_products.json`
- `unmatched_products.json`, `review_queue.json`
- `run_summary.json`, `consumption.json`, `run_report.html`
- `artifacts/*.parquet` — products, clusters, pair_scores (DuckDB-queryable)
- `analytics.json` — per-shop coverage, price spreads

## Quality gate

```powershell
.\scripts\check.ps1      # ruff + mypy + pytest with coverage
pytest
```

## Docker (CPU alternative)

```powershell
docker compose build
docker compose run --rm matcher run --shops tunisianet,mytek --limit 300
docker compose up review
```
