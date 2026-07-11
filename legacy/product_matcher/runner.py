import argparse
import json
import shutil
from pathlib import Path

from .ai import AzureReviewAssist, has_strong_same_sku_evidence
from .dashboard import write_dashboard
from .embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingCache, download_embedding_model
from .matching import HARD_REJECT_CONFLICTS, ProductMatcher, build_clusters, build_families
from .state import MatcherState, file_hash, sha256_json


SHOPS = ["mytek", "spacenet", "tunisianet"]
AI_EXACT_PROMOTION_BLOCKING_CONFLICTS = HARD_REJECT_CONFLICTS | {
    "bundle_marker",
    "color_conflict",
    "ram_gb_conflict",
    "storage_gb_conflict",
}
SAME_SKU_AI_PROMOTION_NOISY_CONFLICTS = {
    "bundle_marker",
    "color_conflict",
    "model_conflict",
    "tier_conflict",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_products(root):
    root = Path(root)
    return {
        shop: dedupe_products_by_url(load_json(root / shop / "products_detailed.json"))[0]
        for shop in SHOPS
    }


def load_products_with_stats(root):
    root = Path(root)
    products = {}
    raw_counts = {}
    removed_counts = {}
    for shop in SHOPS:
        raw = load_json(root / shop / "products_detailed.json")
        deduped, removed = dedupe_products_by_url(raw)
        products[shop] = deduped
        raw_counts[shop] = len(raw)
        removed_counts[shop] = removed
    return products, raw_counts, removed_counts


def dedupe_products_by_url(products):
    seen = set()
    deduped = []
    removed = 0
    for product in products:
        url = str(product.get("url") or "").strip()
        if url:
            if url in seen:
                removed += 1
                continue
            seen.add(url)
        deduped.append(product)
    return deduped, removed


def load_category_groups(root):
    mapping = load_json(Path(root) / "top_category_matches.json")
    return mapping["groups"]


def run_matcher(
    root,
    use_openai=False,
    use_ai=False,
    ai_provider="azure",
    ai_mode="adjudicate",
    ai_model_policy="fastest-passing",
    benchmark_ai=False,
    ai_reviewer=None,
    state_db="matcher_state.sqlite",
    incremental=False,
    full_refresh=False,
    reset_cache=False,
    build_embeddings=False,
    use_embeddings=False,
    download_embedding_model_flag=False,
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    embedding_cache=".matcher_cache/embeddings",
    embedding_device="auto",
    embedding_batch_size=64,
    embedding_top_k=3,
    embedding_min_similarity=0.78,
    refresh_ai_cache=False,
    ai_concurrency=None,
    openai_model="gpt-5.5",
    max_ai_pairs=250,
    auto_threshold=0.92,
    review_threshold=0.75,
    max_bucket_size=120,
    max_candidate_pairs=750000,
):
    root = Path(root)
    if reset_cache:
        reset_local_cache(root, state_db, embedding_cache)
    state = MatcherState(root / state_db)
    state.init()
    products, raw_input_counts, dedupe_removed_counts = load_products_with_stats(root)
    category_groups = load_category_groups(root)
    input_fingerprint = compute_input_fingerprint(root, products)
    if (
        incremental
        and not full_refresh
        and state.latest_input_fingerprint() == input_fingerprint
        and (root / "product_clusters.json").exists()
        and (root / "product_families.json").exists()
    ):
        summary = load_json(root / "match_run_summary.json")
        summary["incremental_cache_hit"] = True
        write_json(root / "match_run_summary.json", summary)
        return summary

    run_id = state.create_run({"input_fingerprint": input_fingerprint})
    for shop in SHOPS:
        state.record_products_snapshot(
            run_id,
            shop,
            root / shop / "products_detailed.json",
            file_hash(root / shop / "products_detailed.json"),
            len(products[shop]),
        )

    ai_enabled = bool(use_ai or use_openai or benchmark_ai)
    if ai_provider != "azure":
        raise ValueError("Only ai_provider='azure' is currently supported")
    if ai_mode not in {"review-assist", "adjudicate"}:
        raise ValueError("ai_mode must be 'review-assist' or 'adjudicate'")
    if ai_model_policy != "fastest-passing":
        raise ValueError("Only ai_model_policy='fastest-passing' is currently supported")

    labels = state.load_labels()
    extra_candidate_pairs = set()
    embedding_summary = {
        "embedding_enabled": bool(use_embeddings or build_embeddings or download_embedding_model_flag),
        "embedding_model": embedding_model if (use_embeddings or build_embeddings or download_embedding_model_flag) else None,
        "embedding_device": embedding_device if (use_embeddings or build_embeddings or download_embedding_model_flag) else None,
        "embedding_rebuilt": 0,
        "embedding_reused": 0,
        "embedding_candidate_pairs": 0,
        "embedding_backend": None,
        "embedding_skipped_blocks": 0,
        "embedding_vector_count": 0,
        "embedding_duration_ms": 0,
        "embedding_top_k": embedding_top_k if use_embeddings else None,
        "embedding_min_similarity": embedding_min_similarity if use_embeddings else None,
    }
    if download_embedding_model_flag:
        download_embedding_model(embedding_model, device=embedding_device)
        embedding_summary["embedding_backend"] = "sentence-transformers"
    if build_embeddings or use_embeddings:
        products_by_id = prepare_products_by_id(products)
        embedding_cache_path = root / embedding_cache
        cache = EmbeddingCache(
            embedding_cache_path,
            embedding_model,
            device=embedding_device,
            batch_size=embedding_batch_size,
        )
        if use_embeddings:
            extra_candidate_pairs, embedding_result = cache.candidate_pairs(
                products_by_id,
                top_k=embedding_top_k,
                min_similarity=embedding_min_similarity,
                rebuild=full_refresh,
            )
            embedding_summary["embedding_candidate_pairs"] = len(extra_candidate_pairs)
        else:
            embedding_result = cache.get_or_build(products_by_id, rebuild=full_refresh)
        embedding_summary["embedding_rebuilt"] = embedding_result.rebuilt_count
        embedding_summary["embedding_reused"] = embedding_result.reused_count
        embedding_summary["embedding_backend"] = embedding_result.backend
        embedding_summary["embedding_skipped_blocks"] = embedding_result.skipped_blocks
        embedding_summary["embedding_vector_count"] = embedding_result.vector_count
        embedding_summary["embedding_duration_ms"] = embedding_result.duration_ms

    matcher = ProductMatcher(
        category_groups=category_groups,
        auto_threshold=auto_threshold,
        review_threshold=review_threshold,
        max_bucket_size=max_bucket_size,
        ai_judge=None,
        max_candidate_pairs=max_candidate_pairs,
        labels=labels,
        extra_candidate_pairs=extra_candidate_pairs,
    )
    result = matcher.match(products)
    ai_summary = default_ai_summary(ai_enabled, ai_provider, ai_mode, ai_model_policy)
    benchmark_results = None
    ai_reviews = None

    if ai_enabled:
        reviewer = ai_reviewer or AzureReviewAssist(
            state=state,
            refresh_cache=refresh_ai_cache,
            concurrency=ai_concurrency,
        )
        if use_ai or use_openai:
            ai_max_items = normalize_max_ai_pairs(max_ai_pairs)
            ai_reviews, ai_summary_update = reviewer.enrich_reviews(
                result["manual_review"],
                max_items=ai_max_items,
            )
            benchmark_results = ai_summary_update.pop(
                "model_benchmark_results",
                {"selected_model": ai_summary_update.get("ai_selected_model"), "models": []},
            )
            ai_summary.update(ai_summary_update)
            if ai_mode == "adjudicate":
                promotion_summary = apply_ai_adjudication(result, ai_reviews, auto_threshold)
                ai_summary.update(promotion_summary)
            write_json(root / "manual_review_queue_ai.json", ai_reviews)
        elif benchmark_ai:
            benchmark_results = reviewer.benchmark_reviews(result["manual_review"])
            ai_summary.update(summary_from_benchmark(benchmark_results))

        write_json(root / "model_benchmark_results.json", benchmark_results or ai_summary)

    summary = {
        **result["summary"],
        "auto_threshold": auto_threshold,
        "review_threshold": review_threshold,
        "max_bucket_size": max_bucket_size,
        "max_candidate_pairs": max_candidate_pairs,
        "openai_enabled": use_openai,
        "openai_model": openai_model if use_openai else None,
        "run_id": run_id,
        "input_fingerprint": input_fingerprint,
        "incremental_cache_hit": False,
        **embedding_summary,
        **ai_summary,
        "input_counts": {shop: len(products[shop]) for shop in SHOPS},
        "raw_input_counts": raw_input_counts,
        "dedupe_removed_counts": dedupe_removed_counts,
        "dedupe_removed_total": sum(dedupe_removed_counts.values()),
    }

    write_json(root / "product_clusters.json", result["clusters"])
    write_json(root / "product_families.json", result["families"])
    write_json(root / "manual_review_queue.json", result["manual_review"])
    write_json(root / "match_run_summary.json", summary)
    state.update_run_summary(run_id, summary)
    state.export_labels(root)
    write_dashboard(root, summary, result["clusters"], result["families"], result["manual_review"], benchmark_results)
    return summary


def prepare_products_by_id(products_by_shop):
    products_by_id = {}
    for shop in SHOPS:
        for index, product in enumerate(products_by_shop.get(shop, [])):
            if product.get("error") or not product.get("title"):
                continue
            product = dict(product)
            product["shop"] = product.get("shop") or shop
            products_by_id[f"{shop}:{index}"] = product
    return products_by_id


def compute_input_fingerprint(root, products):
    root = Path(root)
    payload = {
        "files": {
            str(path.relative_to(root)): file_hash(path)
            for path in [
                root / "mytek" / "products_detailed.json",
                root / "spacenet" / "products_detailed.json",
                root / "tunisianet" / "products_detailed.json",
                root / "top_category_matches.json",
            ]
            if path.exists()
        },
        "counts": {shop: len(products[shop]) for shop in SHOPS},
    }
    return sha256_json(payload)


def reset_local_cache(root, state_db, embedding_cache):
    root = Path(root)
    state_path = root / state_db
    embedding_path = root / embedding_cache
    if state_path.exists():
        state_path.unlink()
    if embedding_path.exists() and embedding_path.is_dir():
        shutil.rmtree(embedding_path)


def default_ai_summary(enabled, provider, mode, model_policy):
    return {
        "ai_enabled": enabled,
        "ai_provider": provider if enabled else None,
        "ai_mode": mode if enabled else None,
        "ai_model_policy": model_policy if enabled else None,
        "ai_selected_model": None,
        "ai_reasoning_effort": None,
        "ai_calls": 0,
        "ai_failures": 0,
        "ai_latency_p50_ms": None,
        "ai_latency_p95_ms": None,
        "ai_schema_valid_rate": None,
        "ai_cache_hits": 0,
        "ai_cache_hit_rate": 0.0,
        "ai_benchmark_calls": 0,
        "ai_benchmark_cache_hits": 0,
        "ai_promoted_edges": 0,
        "ai_blocked_promotions": 0,
        "ai_family_edges": 0,
    }


def summary_from_benchmark(benchmark_results):
    selected = None
    for model in benchmark_results.get("models", []):
        if model.get("deployment") == benchmark_results.get("selected_model"):
            selected = model
            break
    return {
        "ai_selected_model": benchmark_results.get("selected_model"),
        "ai_reasoning_effort": benchmark_results.get("selected_reasoning_effort"),
        "ai_calls": 0,
        "ai_failures": sum(model.get("failures", 0) for model in benchmark_results.get("models", [])),
        "ai_latency_p50_ms": selected.get("latency_p50_ms") if selected else None,
        "ai_latency_p95_ms": selected.get("latency_p95_ms") if selected else None,
        "ai_schema_valid_rate": selected.get("schema_valid_rate") if selected else None,
        "ai_cache_hits": 0,
        "ai_cache_hit_rate": 0.0,
        "ai_benchmark_calls": 0,
        "ai_benchmark_cache_hits": 0,
        "ai_promoted_edges": 0,
        "ai_blocked_promotions": 0,
        "ai_family_edges": 0,
    }


def apply_ai_adjudication(result, ai_reviews, auto_threshold=0.92):
    promoted_edges = []
    family_edges = []
    blocked_promotions = 0
    promoted_keys = set()

    for item in ai_reviews or []:
        if can_promote_ai_match(item, auto_threshold):
            edge = ai_promoted_edge(item)
            promoted_edges.append(edge)
            promoted_keys.add(tuple(sorted([edge["left_id"], edge["right_id"]])))
            item["ai_applied_to_cluster"] = True
        elif can_apply_ai_family(item):
            edge = ai_family_edge(item)
            family_edges.append(edge)
            item["ai_applied_to_family"] = True
        elif item.get("ai_decision") == "match":
            blocked_promotions += 1
            item["ai_applied_to_cluster"] = False

    if not promoted_edges and not family_edges:
        return {
            "ai_promoted_edges": 0,
            "ai_blocked_promotions": blocked_promotions,
            "ai_family_edges": 0,
        }

    result["accepted_edges"].extend(promoted_edges)
    result["family_edges"].extend(promoted_edges)
    result["family_edges"].extend(family_edges)
    result["manual_review"] = [
        item
        for item in result["manual_review"]
        if tuple(sorted([item["left_id"], item["right_id"]])) not in promoted_keys
    ]
    result["clusters"] = build_clusters(result["products_by_id"], result["accepted_edges"])
    result["families"] = build_families(result["products_by_id"], result["family_edges"])
    result["summary"].update(
        {
            "accepted_edges": len(result["accepted_edges"]),
            "review_edges": len(result["manual_review"]),
            "clusters": len(result["clusters"]),
            "family_clusters": len(result["families"]),
        }
    )
    return {
        "ai_promoted_edges": len(promoted_edges),
        "ai_blocked_promotions": blocked_promotions,
        "ai_family_edges": len(family_edges),
    }


def can_promote_ai_match(item, auto_threshold=0.92):
    if item.get("ai_relationship_type") != "exact_match":
        return False
    try:
        confidence = float(item.get("ai_confidence", 0.0))
    except (TypeError, ValueError):
        return False
    if confidence < auto_threshold:
        return False
    conflicts = set(item.get("conflicts") or [])
    if has_strong_same_sku_evidence(item):
        conflicts -= SAME_SKU_AI_PROMOTION_NOISY_CONFLICTS
    return not (conflicts & AI_EXACT_PROMOTION_BLOCKING_CONFLICTS)


def can_apply_ai_family(item):
    if item.get("ai_relationship_type") != "same_family":
        return False
    try:
        return float(item.get("ai_confidence", 0.0)) >= 0.75
    except (TypeError, ValueError):
        return False


def ai_promoted_edge(item):
    confidence = round(float(item.get("ai_confidence", item.get("confidence", 0.0))), 4)
    evidence = dict(item.get("evidence") or {})
    rule_conflicts = sorted(set(item.get("rule_conflicts", item.get("conflicts") or [])))
    ai_conflicts = sorted(set(item.get("ai_conflicts") or []))
    evidence["ai_decision"] = item.get("ai_decision")
    evidence["ai_confidence"] = confidence
    evidence["ai_reason"] = item.get("reason")
    evidence["ai_model_used"] = item.get("model_used")
    evidence["ai_reasoning_effort_used"] = item.get("reasoning_effort_used")
    evidence["ai_matched_attributes"] = item.get("matched_attributes", [])
    evidence["rule_conflicts_resolved_by_ai"] = rule_conflicts
    evidence["ai_reported_conflicts"] = ai_conflicts
    return {
        "left_id": item["left_id"],
        "right_id": item["right_id"],
        "left_shop": item.get("left_shop"),
        "right_shop": item.get("right_shop"),
        "decision": "match",
        "confidence": confidence,
        "method": "embedding_ai",
        "relationship_type": "exact_match",
        "evidence": evidence,
        "conflicts": [],
        "left_product": item.get("left_product"),
        "right_product": item.get("right_product"),
    }


def ai_family_edge(item):
    confidence = round(float(item.get("ai_confidence", item.get("confidence", 0.0))), 4)
    evidence = dict(item.get("evidence") or {})
    evidence["ai_relationship_type"] = item.get("ai_relationship_type")
    evidence["ai_confidence"] = confidence
    evidence["ai_reason"] = item.get("reason")
    evidence["ai_model_used"] = item.get("model_used")
    evidence["ai_reasoning_effort_used"] = item.get("reasoning_effort_used")
    evidence["ai_matched_attributes"] = item.get("matched_attributes", [])
    return {
        "left_id": item["left_id"],
        "right_id": item["right_id"],
        "left_shop": item.get("left_shop"),
        "right_shop": item.get("right_shop"),
        "decision": "review",
        "confidence": confidence,
        "method": "embedding_ai",
        "relationship_type": "same_family",
        "evidence": evidence,
        "conflicts": item.get("conflicts", []),
        "left_product": item.get("left_product"),
        "right_product": item.get("right_product"),
    }


def normalize_max_ai_pairs(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "all":
        return None
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Match products across Mytek, Spacenet, and Tunisianet.")
    parser.add_argument("--root", default=".", help="Workspace root containing shop folders.")
    parser.add_argument("--use-ai", action="store_true", help="Use Azure AI review assist for manual review pairs.")
    parser.add_argument("--use-openai", action="store_true", help="Backward-compatible alias for --use-ai.")
    parser.add_argument("--ai-provider", default="azure", choices=["azure"])
    parser.add_argument("--ai-mode", default="adjudicate", choices=["review-assist", "adjudicate"])
    parser.add_argument("--ai-model-policy", default="fastest-passing", choices=["fastest-passing"])
    parser.add_argument("--benchmark-ai", action="store_true", help="Benchmark Azure AI deployments on review pairs.")
    parser.add_argument("--refresh-ai-cache", action="store_true", help="Refresh cached Azure AI review decisions.")
    parser.add_argument("--ai-concurrency", type=int, default=None, help="Concurrent Azure AI review calls.")
    parser.add_argument("--build-embeddings", action="store_true", help="Build local embedding cache without using it for matching.")
    parser.add_argument("--use-embeddings", action="store_true", help="Use local embedding neighbors for candidate discovery.")
    parser.add_argument("--download-embedding-model", action="store_true", help="Download and verify the local embedding model.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--embedding-cache", default=".matcher_cache/embeddings")
    parser.add_argument("--embedding-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--embedding-top-k", type=int, default=3)
    parser.add_argument("--embedding-min-similarity", type=float, default=0.78)
    parser.add_argument("--incremental", action="store_true", help="Skip unchanged work when inputs match the last run.")
    parser.add_argument("--full-refresh", action="store_true", help="Force a full run even when incremental inputs are unchanged.")
    parser.add_argument("--reset-cache", action="store_true", help="Remove local matcher SQLite/embedding cache before running.")
    parser.add_argument("--openai-model", default="gpt-5.5", help=argparse.SUPPRESS)
    parser.add_argument("--max-ai-pairs", default=250, help="Maximum ambiguous pairs to send to OpenAI, or 'all'.")
    parser.add_argument("--auto-threshold", type=float, default=0.92)
    parser.add_argument("--review-threshold", type=float, default=0.75)
    parser.add_argument("--max-bucket-size", type=int, default=120)
    parser.add_argument("--max-candidate-pairs", type=int, default=750000)
    args = parser.parse_args(argv)

    summary = run_matcher(
        args.root,
        use_openai=args.use_openai,
        use_ai=args.use_ai or args.use_openai,
        ai_provider=args.ai_provider,
        ai_mode=args.ai_mode,
        ai_model_policy=args.ai_model_policy,
        benchmark_ai=args.benchmark_ai,
        incremental=args.incremental,
        full_refresh=args.full_refresh,
        reset_cache=args.reset_cache,
        build_embeddings=args.build_embeddings,
        use_embeddings=args.use_embeddings,
        download_embedding_model_flag=args.download_embedding_model,
        embedding_model=args.embedding_model,
        embedding_cache=args.embedding_cache,
        embedding_device=args.embedding_device,
        embedding_batch_size=args.embedding_batch_size,
        embedding_top_k=args.embedding_top_k,
        embedding_min_similarity=args.embedding_min_similarity,
        refresh_ai_cache=args.refresh_ai_cache,
        ai_concurrency=args.ai_concurrency,
        openai_model=args.openai_model,
        max_ai_pairs=args.max_ai_pairs,
        auto_threshold=args.auto_threshold,
        review_threshold=args.review_threshold,
        max_bucket_size=args.max_bucket_size,
        max_candidate_pairs=args.max_candidate_pairs,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
