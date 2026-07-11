"""Live AI tier validation: run a real sample through every configured model,
measure latency / JSON validity / token usage, and recommend a batch size.

Run this before the full pipeline run to catch key, model, or quota problems
while they are still cheap.
"""

import statistics
import time

from rich.console import Console
from rich.table import Table

from .ai.client import OpenCodeClient, RateLimited, TransportError
from .ai.prompts import SYSTEM_PROMPT, batch_user_prompt
from .ai.schemas import parse_batch_response
from .config import load_config
from .state.db import StateDB

BATCH_SIZE_CANDIDATES = [4, 8, 12, 16]
REQUESTS_PER_MODEL = 4


def _sample_pairs(db, sample_size):
    """Real ambiguous pairs from the imported review queue (best benchmark data)."""
    items, _total = db.query_review_queue(offset=0, limit=sample_size)
    pairs = []
    products = {}
    for item in items:
        left, right = item["left"], item["right"]
        products[left["id"]] = left
        products[right["id"]] = right
        pairs.append(
            {
                "pair_id": item["pair_id"],
                "left_id": left["id"],
                "right_id": right["id"],
                "rule_confidence": item.get("rule_confidence"),
                "rule_conflicts": item.get("rule_conflicts") or [],
                "matched_attributes": item.get("matched_attributes") or [],
            }
        )
    return pairs, products


def _bench_model(client, model_name, pairs, products, batch_size, requests, base_url=None):
    latencies = []
    valid = 0
    attempted = 0
    input_tokens = output_tokens = 0
    error = None
    for i in range(requests):
        batch = pairs[i * batch_size : (i + 1) * batch_size]
        if not batch:
            break
        expected = [p["pair_id"] for p in batch]
        prompt = batch_user_prompt(batch, products)
        started = time.perf_counter()
        try:
            text, usage = client.chat(model_name, SYSTEM_PROMPT, prompt, base_url=base_url)
        except RateLimited as exc:
            error = f"rate limited (retry_after={exc.retry_after})"
            break
        except TransportError as exc:
            error = f"transport error: {exc}"
            break
        latencies.append(time.perf_counter() - started)
        input_tokens += usage["input_tokens"]
        output_tokens += usage["output_tokens"]
        parsed = parse_batch_response(text, expected)
        valid += len(parsed)
        attempted += len(batch)
    return {
        "model": model_name,
        "requests": len(latencies),
        "attempted_pairs": attempted,
        "valid_pairs": valid,
        "validity": valid / attempted if attempted else 0.0,
        "median_latency": statistics.median(latencies) if latencies else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens_per_pair": (input_tokens + output_tokens) / attempted if attempted else 0,
        "error": error,
    }


def run_benchmark(config_path=None, sample_size=50, console=None):
    console = console or Console()
    cfg = load_config(config_path)
    if not cfg.ai.api_key:
        console.print(f"[red]{cfg.ai.api_key_env} is not set — cannot benchmark live tiers.[/red]")
        raise SystemExit(1)

    db = StateDB(cfg.state_db_path)
    try:
        pairs, products = _sample_pairs(db, sample_size)
    finally:
        db.close()
    if len(pairs) < 8:
        console.print(
            "[yellow]Review queue has too few pairs to benchmark with — "
            "run the pipeline once first (even --no-ai) to populate it.[/yellow]"
        )
        raise SystemExit(1)
    console.print(f"Benchmarking with {len(pairs)} real ambiguous pairs from the review queue.\n")

    client = OpenCodeClient(
        cfg.ai.base_url,
        cfg.ai.api_key,
        timeout=cfg.ai.request_timeout,
        max_retries=1,
    )
    try:
        from .ai.tiers import GO_ENDPOINT_TIERS, PAID_TIERS, TIER_ORDER

        zen_models = set(client.list_models())
        go_models = set(client.list_models(base_url=cfg.ai.go_base_url))
        discovered = zen_models | go_models
        if discovered:
            console.print(
                f"[green]OK[/green] model discovery: {len(zen_models)} Zen + {len(go_models)} Go models on this key"
            )
        else:
            console.print(
                "[yellow]WARN[/yellow] model discovery failed; benchmarking configured list blindly"
            )

        results = []
        batch_size = max(1, cfg.ai.batch_pairs)

        for tier in TIER_ORDER:
            for name in cfg.ai.tiers.get(tier, []):
                if discovered and name not in discovered:
                    results.append(
                        {
                            "model": name,
                            "tier": tier,
                            "error": "not on key",
                            "requests": 0,
                            "validity": 0.0,
                            "median_latency": None,
                            "tokens_per_pair": 0,
                            "attempted_pairs": 0,
                            "valid_pairs": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                        }
                    )
                    continue
                tier_base_url = cfg.ai.go_base_url if tier in GO_ENDPOINT_TIERS else cfg.ai.base_url
                tier_models = go_models if tier in GO_ENDPOINT_TIERS else zen_models
                if discovered and name not in tier_models:
                    results.append(
                        {
                            "model": name,
                            "tier": tier,
                            "error": "not on this endpoint",
                            "requests": 0,
                            "validity": 0.0,
                            "median_latency": None,
                            "tokens_per_pair": 0,
                            "attempted_pairs": 0,
                            "valid_pairs": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                        }
                    )
                    continue
                console.print(f"  testing [cyan]{name}[/cyan] ({tier})...")
                outcome = _bench_model(
                    client,
                    name,
                    pairs,
                    products,
                    batch_size,
                    REQUESTS_PER_MODEL,
                    base_url=tier_base_url,
                )
                outcome["tier"] = tier
                results.append(outcome)

        table = Table(title=f"Tier benchmark (batch={batch_size})", border_style="dim")
        for column in (
            "Tier",
            "Model",
            "Req",
            "Validity",
            "Median lat",
            "Tok/pair",
            "Cost/1K pairs",
            "Status",
        ):
            table.add_column(column)
        for r in results:
            price = cfg.ai.price_for(r["model"])
            cost_1k = (
                (r["tokens_per_pair"] * 1000 / 1_000_000) * ((price.input + price.output) / 2)
                if r["tokens_per_pair"] and r["tier"] in PAID_TIERS
                else 0.0
            )
            table.add_row(
                r["tier"],
                r["model"],
                str(r["requests"]),
                f"{r['validity'] * 100:.0f}%" if r["attempted_pairs"] else "-",
                f"{r['median_latency']:.1f}s" if r["median_latency"] else "-",
                f"{r['tokens_per_pair']:.0f}" if r["tokens_per_pair"] else "-",
                f"${cost_1k:.3f}" if cost_1k else "free",
                f"[red]{r['error']}[/red]" if r.get("error") else "[green]ok[/green]",
            )
        console.print(table)

        # --- batch size recommendation on the best working model ---
        working = [r for r in results if not r.get("error") and r["validity"] >= 0.8]
        if working:
            best = working[0]
            console.print(f"\nBatch-size sweep on [cyan]{best['model']}[/cyan]:")
            sweep_table = Table(border_style="dim")
            for column in ("Batch", "Validity", "Median lat", "Pairs/min (1 worker)"):
                sweep_table.add_column(column)
            recommendation = batch_size
            for size in BATCH_SIZE_CANDIDATES:
                outcome = _bench_model(client, best["model"], pairs, products, size, 2)
                throughput = size / outcome["median_latency"] * 60 if outcome["median_latency"] else 0
                sweep_table.add_row(
                    str(size),
                    f"{outcome['validity'] * 100:.0f}%",
                    f"{outcome['median_latency']:.1f}s" if outcome["median_latency"] else "-",
                    f"{throughput:.0f}",
                )
                if outcome["validity"] >= 0.95:
                    recommendation = size
            console.print(sweep_table)
            console.print(
                f"\n[bold]Recommended ai.batch_pairs: {recommendation}[/bold] "
                f"(largest size holding >=95% JSON validity)"
            )
        else:
            console.print(
                "[red]No model produced valid judgements — check key, quota, and tier config.[/red]"
            )
    finally:
        client.close()
