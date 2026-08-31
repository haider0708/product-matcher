# Product Matcher v3

Cross-shop product entity resolution for 58 Tunisian retail shops: decide, for every pair of
products from different shops, whether they are the *same* product, and group the ones that are.

**bge-m3** embeddings + exact global kNN + BM25 for retrieval, rule scoring, a
**bge-reranker-v2-m3** cross-encoder as a cheap negative filter, **Claude Opus 5** adjudication
for everything that survives it, cannot-link-constrained clustering, parquet artifacts, and a
paginated review UI.

## Pipeline

```
58 shop JSONs  (160,220 products)
  -> Ingest / clean / normalize
  -> bge-m3 embeddings + global kNN (top 15 @ >=0.55) + BM25
  -> Hybrid candidates (8,003,865 pairs, cached as parquet)
  -> Rule scoring
       | barcode / SKU identity -----------------------> Cluster edge
       | hard conflict (storage, model, capacity, ...) -> CANNOT-LINK
       | ambiguous -> cross-encoder reranker
            | <= 0.10 -----------------------> reject + CANNOT-LINK
            | otherwise -> Claude Opus 5 -> same / family / related / different
                 | same ---------------------> Cluster edge
                 | different ----------------> CANNOT-LINK
                 | budget exhausted ---------> Review UI
  -> Constrained clustering (union-find that honours cannot-link)
  -> Recall audit sweeps
  -> JSON + Parquet outputs + HTML report + eval metrics
```

### Two things worth knowing before you trust a number

**The reranker does not auto-accept anything.** `accept_threshold` is `1.01`, which a sigmoid
output in [0,1] can never reach. This is deliberate. At the previous 0.93 gate the reranker
auto-accepted 172,735 pairs (81.8% of all cluster edges) with no downstream check, and an audit
of the 2026-08-30 run measured roughly 1 edge in 3 wrong — enough, through union-find, to chain
every Focus hob and oven into a single 1,149-member "product". Error rate fell with score but
never far enough (12–22% wrong even above 0.999), and that is not a rate you hand to a
transitive operation. The reranker keeps its real job: throwing out obvious non-pairs cheaply.
Everything else gets an Opus verdict. `reranker_accepted: 0` in a run summary is correct, not
a bug.

**The recall sweep cannot currently find anything.** It searches top-5 @ 0.80 while main
retrieval already searched top-15 @ 0.55, so its candidate set is a strict subset of pairs that
were already judged. It reports "0 new pairs" and that is structurally guaranteed, not evidence
that no match was missed. Measured recall against a wider kNN probe is ~74.8%. Raising
`audit.neighbor_top_k` to sweep ranks 16–50 does surface real matches (~5% yield) but costs
real adjudication money, so it is left off by default.

## Setup

```powershell
cd v3
.\scripts\setup.ps1              # venv + torch + all deps + .env template
copy .env.example .env           # then set ANTHROPIC_FOUNDRY_API_KEY
.\.venv\Scripts\Activate.ps1
matcher doctor                   # verify data, device, deps, API key, model reachability
```

The shop JSON is **not in this repository** (it is ~576 MB, past GitHub's limits). Point
`data.input_root` in `config/default.yaml`, or `MATCHER_INPUT_ROOT`, at a directory of
per-shop `products_detailed.json` files.

CUDA is optional and absent from the machine that produced the shipped run. On CPU the
cross-encoder is the bottleneck (~8.9 pairs/s at `batch_size: 32` on 8 cores); scores are
cached in SQLite, so only new pairs cost anything on a rerun.

If your network mangles long downloads, fetch `BAAI/bge-reranker-v2-m3` by hand and set
`MATCHER_RERANKER_MODEL_PATH` to the directory. That path is *not* part of the reranker cache
key, so switching between a local copy and the hub does not invalidate computed scores.

## Run

```powershell
matcher run                            # full 58-shop run
matcher run --shops tunisianet,mytek,zoom --limit 400   # smoke run
matcher run --no-ai                    # rules + reranker only (adjudicates nothing)
matcher run --fresh                    # ignore cached stage artifacts
matcher run --budget 200               # LLM spend cap in USD
matcher report                         # last run summary + per-model consumption
matcher eval                           # per-layer precision/recall against labels
matcher export-matches                 # stable JSON at v3/exports/
matcher groundtruth                    # draw a stratified sample for human labelling
```

`--no-ai` does not degrade gracefully: with the reranker's accept gate closed, no AI means no
cluster edges except barcode/SKU identity. It is a plumbing test, not a cheap mode.

## Adjudication

`claude-opus-5` over the Anthropic Messages API, against Azure AI Foundry by default
(`ai.base_url`). Verdicts are cached in SQLite keyed by pair content hash + prompt version, so
reruns and threshold sweeps are nearly free — the 2026-08-30 veto run cost $611 because 475,261
of 479,263 judged pairs were cache hits.

Prompts ask for a bare verdict with no written justification; that alone cut output tokens by
roughly an order of magnitude. Opus 5's adaptive thinking is pinned off (`ai.thinking:
"disabled"`) because it is on by default and billed as output tokens.

429s trigger a per-model cooldown and reroute; repeated failures trip a circuit breaker. When
the budget is exhausted the remaining pairs go to human review rather than being dropped.

## Clustering

Union-find is transitive; rejection is not. If A–B and B–C are accepted, plain union-find
merges A and C even when A–C was *explicitly* rejected — which is how 21,443 rejected pairs
ended up inside clusters, spread across 833 clusters and 14,408 products.

Clustering therefore runs against a cannot-link set built from every rejecting route (reranker,
classifier, LLM, human) plus rule hard conflicts. Edges are applied strongest-first, so when a
merge must be refused it is the weakest evidence that loses. The last full run built 1,291,522
constraints and refused 12,973 merges, taking violations from 21,443 to **0** and the largest
cluster from 764 members to 50.

Family clusters are deliberately *un*constrained: "different product, same family" is exactly
what a family groups together.

## Review UI

```powershell
matcher review    # http://127.0.0.1:8090
```

Paginated SQLite-backed queue, server-side filters (shop / reason / confidence band / labeled),
cluster browser with split action, ground-truth labelling mode, stats panel.
Keyboard: **A** match · **F** family · **R** reject · **S** skip.

### Many reviewers at once

There is no sign-in. Every browser is given an opaque session id on its first request
and is handed a **reserved batch** of 25 unlabelled pairs (`review.lease_size`) that no
other reviewer can be served, for 45 minutes (`review.lease_minutes`). Closing the tab
returns the batch to the pool when the lease expires; a refresh resumes the same batch.

Without reservations every reviewer is served the identical head of the same list, so
the queue is worked N times over and drains at 1/N of its apparent rate. Two reviewers
racing on one pair is settled by a single atomic write: the second gets **409** and is
told whose decision stands, rather than silently replacing it. Undo is scoped to your
own decisions.

Type your name in the header if you want the leaderboard to show it. It is a label, not
a login — the reservation lane is the session id, so two people who both type "Ahmed"
still get disjoint work.

### Hosting the queue for a team

```powershell
matcher review-bundle                 # dist/review/ : queue DB + cluster JSON, no AI cache
# ship dist/review to the host, run serve.py behind nginx
matcher review-import path/to/review.sqlite --dry-run   # preview the merge
matcher review-import path/to/review.sqlite             # decisions -> local state DB
```

`review-bundle` drops the pipeline-only tables (the 1.2M-row AI cache and the training
pairs), taking the database from ~956 MB to ~432 MB, ~84 MB gzipped.

`review-import` never overwrites a local decision and never picks a winner when two
people disagree: conflicts are listed for a human to settle. Imported labels flow into
`labels`, which the next `run` applies as overrides during routing.

## Outputs

`run` writes to `<data.output_root>/run_<timestamp>/`, mirrored to `latest/`:

- `matched_products.json`, `product_families.json`, `related_products.json`
- `unmatched_products.json`, `review_queue.json`
- `run_summary.json`, `consumption.json`, `run_report.html`
- `artifacts/*.parquet` — products, clusters, pair_scores (DuckDB-queryable)
- `analytics.json` — per-shop coverage, price spreads

`matcher export-matches` additionally writes a stable, run-stamped copy to `v3/exports/`
(`matched_products.json`, a flat `matched_products_flat.json`/`.jsonl` index, and
`export_manifest.json`).

The manifest names shops whose prices are off by a constant factor at the source —
`koktahome`, `imag` and `topbureau` publish figures ~1000× off their cluster peers, a
thousands-separator bug in the upstream scrapers. They are **named rather than silently
rescaled**: multiplying a price by a guessed 1000 is a worse failure than publishing one
labelled untrustworthy. The matches for those shops are fine; only their prices are wrong.

### Last full run (2026-08-30)

| | |
|---|---|
| Products in | 160,220 |
| Candidate pairs | 8,003,865 |
| Clusters | 18,261 |
| Matched products | 65,564 |
| Unmatched | 94,656 |
| Review queue | 159,373 |
| Rejected pairs inside a cluster | 0 |

## Measurement caveat

Every precision figure this project has produced so far is a model grading itself or its own
upstream: Opus judging the reranker, or Opus judging pairs Opus routed. `matcher groundtruth`
draws a 399-pair stratified sample spanning every route for human labelling; until that is
labelled, treat per-layer precision as unvalidated. `matcher eval` reports a layer that decided
nothing as UNMEASURED rather than clean, and flags the rules layer as circular.

## Quality gate

```powershell
.\scripts\check.ps1      # ruff + mypy + pytest with coverage
pytest                   # 124 tests
```

## Docker (CPU alternative)

```powershell
docker compose build
docker compose run --rm matcher run --shops tunisianet,mytek --limit 300
docker compose up review
```
