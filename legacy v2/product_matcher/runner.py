import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .dashboard import write_dashboard
from .embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingCache,
    download_embedding_model,
)
from .ingest import (
    build_family_key,
    build_variant_signature,
    discover_shop_files,
    load_retail_catalog,
)
from .matching import (
    HARD_REJECT_CONFLICTS,
    ProductMatcher,
    build_clusters,
    build_families,
)
from .state import MatcherState, file_hash, pair_key_from_products, sha256_json

SHOPS = []
AI_PROFILE_PROMPT_VERSION = "retail-profile-v1"
AI_PAIR_PROMPT_VERSION = "retail-pair-v1"
AI_PROFILE_SCHEMA_VERSION = "1"
AI_PAIR_SCHEMA_VERSION = "1"
DEFAULT_AI_MODEL = "selected-azure-model"
DEFAULT_REASONING_EFFORT = "xhigh"
AI_EXACT_PROMOTION_BLOCKING_CONFLICTS = HARD_REJECT_CONFLICTS | {
    "bundle_marker",
    "color_conflict",
    "ram_gb_conflict",
    "storage_gb_conflict",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def dedupe_products_by_url(products):
    seen = set()
    deduped = []
    removed = 0
    for product in products:
        url = str(product.get("url") or "").strip()
        if url and url in seen:
            removed += 1
            continue
        if url:
            seen.add(url)
        deduped.append(product)
    return deduped, removed


def run_matcher(
    input_root=None,
    output_root=".",
    root=None,
    use_openai=False,
    use_ai=False,
    ai_provider="azure",
    ai_mode="maximum",
    ai_model_policy="fastest-passing",
    benchmark_ai=False,
    ai_service=None,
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
    ai_batch_size=1,
    openai_model=None,
    max_ai_pairs="all",
    auto_threshold=0.92,
    review_threshold=0.75,
    max_bucket_size=250,
    max_candidate_pairs=750000,
    recall_mode="balanced",
    retrievers=None,
    ann_backends=None,
    resume_run=False,
    audit_clusters=False,
    export_candidates=False,
):
    if root and input_root is None:
        input_root = Path(root)
    input_root = Path(input_root or ".")
    shop_files = discover_shop_files(input_root)
    if not shop_files:
        raise RuntimeError(
            f"No retail shop product files found under {input_root}. "
            "Expected one products_detailed.json file inside each shop folder."
        )
    output_root = Path(output_root or ".")
    output_root.mkdir(parents=True, exist_ok=True)
    state = MatcherState(output_root / state_db)
    state.init()

    if reset_cache:
        reset_local_cache(output_root, state_db, embedding_cache)
        state = MatcherState(output_root / state_db)
        state.init()

    catalog = load_retail_catalog(input_root)
    state.record_canonical_products(catalog.products)
    input_fingerprint = compute_input_fingerprint(input_root, catalog)
    if (
        incremental
        and not full_refresh
        and state.latest_input_fingerprint() == input_fingerprint
        and (output_root / "product_clusters.json").exists()
        and (output_root / "product_families.json").exists()
    ):
        summary = load_json(output_root / "match_run_summary.json")
        summary.update(
            {
                "incremental_cache_hit": True,
                "ai_profile_calls": 0,
                "ai_profile_cache_hits": summary.get("products_loaded", 0),
                "ai_judgement_calls": 0,
                "ai_judgement_cache_hits": summary.get("ai_reviewed_pairs", 0),
            }
        )
        write_json(output_root / "match_run_summary.json", summary)
        return summary

    run_id = state.create_run(
        {"input_fingerprint": input_fingerprint, "input_root": str(input_root)}
    )
    shop_counts = {}
    for product in catalog.products:
        shop_counts[product.get("shop")] = shop_counts.get(product.get("shop"), 0) + 1
    for shop, path in shop_files.items():
        state.record_products_snapshot(
            run_id, shop, path, file_hash(path), shop_counts.get(shop, 0)
        )

    ai_enabled = bool(use_ai or use_openai or benchmark_ai)
    effective_ai_concurrency = normalize_concurrency(ai_concurrency)
    effective_ai_batch_size = normalize_concurrency(ai_batch_size)
    if ai_provider not in {"azure", "openai", "ollama"}:
        raise ValueError("ai_provider must be 'azure', 'openai', or 'ollama'")
    if ai_mode not in {"review-assist", "adjudicate", "maximum"}:
        raise ValueError("ai_mode must be 'review-assist', 'adjudicate', or 'maximum'")

    ai_summary = default_ai_summary(ai_enabled, ai_mode)
    model_benchmark_results = {
        "selected_model": None,
        "selected_reasoning_effort": None,
        "models": [],
    }
    if ai_enabled and ai_service is None:
        ai_service = _build_ai_service(
            ai_provider=ai_provider,
            ai_concurrency=effective_ai_concurrency,
            openai_model=openai_model,
        )
    if (
        ai_enabled
        and hasattr(ai_service, "benchmark_products")
        and (benchmark_ai or ai_model_policy == "fastest-passing")
    ):
        model_benchmark_results = ai_service.benchmark_products(catalog.products)
        ai_summary.update(
            {
                "ai_selected_model": model_benchmark_results.get("selected_model"),
                "ai_reasoning_effort": model_benchmark_results.get(
                    "selected_reasoning_effort"
                ),
                "ai_benchmark_sample_size": model_benchmark_results.get(
                    "sample_size", 0
                ),
            }
        )
    if ai_enabled and ai_mode == "maximum":
        profile_summary = profile_all_products(
            catalog.products,
            state,
            ai_service,
            refresh_ai_cache,
            concurrency=effective_ai_concurrency,
        )
        ai_summary.update(profile_summary)

    extra_candidate_pairs = set()
    embedding_summary = default_embedding_summary(
        use_embeddings or build_embeddings or download_embedding_model_flag,
        embedding_model,
        embedding_device,
    )
    if download_embedding_model_flag:
        download_embedding_model(embedding_model, device=embedding_device)
        embedding_summary["embedding_backend"] = "sentence-transformers"
    if build_embeddings or use_embeddings:
        products_by_id = {product["stable_id"]: product for product in catalog.products}
        cache = EmbeddingCache(
            output_root / embedding_cache,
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
                ann_backends=normalize_list_option(ann_backends)
                or ["faiss", "hnsw", "sklearn", "nested"],
            )
        else:
            embedding_result = cache.get_or_build(products_by_id, rebuild=full_refresh)
        embedding_summary.update(
            {
                "embedding_rebuilt": embedding_result.rebuilt_count,
                "embedding_reused": embedding_result.reused_count,
                "embedding_candidate_pairs": len(extra_candidate_pairs),
                "embedding_backend": embedding_result.backend,
                "embedding_skipped_blocks": embedding_result.skipped_blocks,
                "embedding_vector_count": embedding_result.vector_count,
                "embedding_duration_ms": embedding_result.duration_ms,
                "embedding_ann_backend": getattr(
                    embedding_result, "ann_backend", "nested"
                ),
            }
        )

    matcher = ProductMatcher(
        auto_threshold=auto_threshold,
        review_threshold=review_threshold,
        max_bucket_size=max_bucket_size,
        max_candidate_pairs=max_candidate_pairs,
        labels=state.load_labels(),
        extra_candidate_pairs=extra_candidate_pairs,
        recall_mode=recall_mode,
        retrievers=retrievers,
    )
    result = matcher.match(catalog.products)
    ai_reviews = []
    if ai_enabled and ai_mode in {"adjudicate", "maximum"}:
        ai_input_pairs = (
            result["candidate_edges"]
            if recall_mode == "exhaustive"
            else result["manual_review"]
        )
        ai_reviews, judgement_summary = adjudicate_review_pairs(
            ai_input_pairs,
            state,
            ai_service,
            max_items=normalize_max_ai_pairs(max_ai_pairs),
            refresh_cache=refresh_ai_cache,
            concurrency=effective_ai_concurrency,
            batch_size=effective_ai_batch_size,
        )
        ai_summary.update(judgement_summary)
        ai_summary["ai_total_tokens"] = int(
            ai_summary.get("ai_profile_tokens") or 0
        ) + int(judgement_summary.get("ai_judgement_tokens") or 0)
        promotion_summary = apply_ai_adjudication(result, ai_reviews, auto_threshold)
        ai_summary.update(promotion_summary)
    elif ai_enabled:
        ai_reviews = result["manual_review"]

    unmatched_products = build_unmatched_products(catalog.products, result)

    summary = {
        **result["summary"],
        "run_id": run_id,
        "input_root": str(input_root),
        "input_fingerprint": input_fingerprint,
        "incremental_cache_hit": False,
        "shop_count": catalog.summary["shop_count"],
        "raw_rows": catalog.summary["raw_rows"],
        "products_loaded": catalog.summary["canonical_products"],
        "duplicate_rows_merged": catalog.summary["duplicate_rows_merged"],
        "non_product_or_error": catalog.summary["non_product_or_error"],
        "shop_identifier_reliability": catalog.shop_reliability,
        "auto_threshold": auto_threshold,
        "review_threshold": review_threshold,
        "max_bucket_size": max_bucket_size,
        "max_candidate_pairs": max_candidate_pairs,
        "recall_mode": recall_mode,
        "retrievers": normalize_list_option(retrievers)
        or ["identifiers", "title", "lsh", "embeddings", "ai-profile"],
        "ann_backends": normalize_list_option(ann_backends) or ["sklearn"],
        "resume_run": bool(resume_run),
        "audit_clusters": bool(audit_clusters),
        "unmatched_products": len(unmatched_products),
        **embedding_summary,
        **ai_summary,
        "ai_concurrency": effective_ai_concurrency if ai_enabled else 0,
        "ai_batch_size": effective_ai_batch_size if ai_enabled else 0,
    }

    write_json(output_root / "product_clusters.json", result["clusters"])
    write_json(output_root / "product_families.json", result["families"])
    write_json(output_root / "related_products.json", result["related_products"])
    write_json(output_root / "unmatched_products.json", unmatched_products)
    write_json(output_root / "canonical_products.json", catalog.products)
    write_json(output_root / "manual_review_queue.json", result["manual_review"])
    write_json(output_root / "manual_review_queue_ai.json", ai_reviews)
    write_json(output_root / "match_run_summary.json", summary)
    if export_candidates or recall_mode == "exhaustive":
        write_jsonl(output_root / "candidate_pairs.jsonl", result["candidate_edges"])
    if hasattr(ai_service, "benchmark_results"):
        model_benchmark_results = ai_service.benchmark_results
    if not model_benchmark_results.get("selected_model") and ai_summary.get(
        "ai_selected_model"
    ):
        model_benchmark_results["selected_model"] = ai_summary.get("ai_selected_model")
        model_benchmark_results["selected_reasoning_effort"] = ai_summary.get(
            "ai_reasoning_effort"
        )
    write_json(output_root / "model_benchmark_results.json", model_benchmark_results)
    state.record_pair_candidates(
        run_id,
        [
            *result["accepted_edges"],
            *result["family_edges"],
            *result["related_edges"],
            *result["manual_review"],
            *ai_reviews,
        ],
    )
    state.record_retrieval_candidates(run_id, result["candidate_edges"])
    state.record_unmatched_products(run_id, unmatched_products)
    state.record_clusters(run_id, result["clusters"], "exact_match")
    state.record_clusters(run_id, result["families"], "same_family")
    state.record_clusters(
        run_id, result["related_products"], "related_accessory_or_compatible"
    )
    state.update_run_summary(run_id, summary)
    state.export_labels(output_root)
    write_dashboard(
        output_root,
        summary,
        result["clusters"],
        result["families"],
        result["manual_review"],
        model_benchmark_results,
    )
    return summary


def write_jsonl(path, values):
    Path(path).write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
        encoding="utf-8",
    )


def profile_all_products(
    products, state, ai_service, refresh_cache=False, concurrency=None
):
    effective_concurrency = normalize_concurrency(concurrency)
    calls = 0
    cache_hits = 0
    total_tokens = 0
    total_latency_ms = 0
    results = [None] * len(products)
    live_items = []
    cache_requests = {}

    if not refresh_cache:
        for index, product in enumerate(products):
            model = getattr(ai_service, "model", DEFAULT_AI_MODEL)
            effort = getattr(ai_service, "reasoning_effort", DEFAULT_REASONING_EFFORT)
            cache_requests[index] = (
                product["stable_id"],
                product["profile_input_hash"],
                model,
                AI_PROFILE_PROMPT_VERSION,
                effort,
                AI_PROFILE_SCHEMA_VERSION,
            )
        profile_cache = state.get_product_profile_cache_many(cache_requests.values())
    else:
        profile_cache = {}

    for index, product in enumerate(products):
        model = getattr(ai_service, "model", DEFAULT_AI_MODEL)
        effort = getattr(ai_service, "reasoning_effort", DEFAULT_REASONING_EFFORT)
        request = cache_requests.get(index)
        cached = profile_cache.get(request) if request else None
        if cached:
            cache_hits += 1
            results[index] = (cached, model, effort, False)
        elif ai_service and hasattr(ai_service, "profile_product"):
            live_items.append((index, product, model, effort))
        else:
            results[index] = (deterministic_profile(product), model, effort, False)

    calls = len(live_items)
    if calls or cache_hits:
        print(
            f"AI profile: {cache_hits} cached, {calls} live product profiles "
            f"(concurrency={effective_concurrency})",
            flush=True,
        )
    for index, product, model, effort, profile in run_profile_calls(
        live_items, ai_service, effective_concurrency
    ):
        model = profile.get("model_used", getattr(ai_service, "model", model))
        effort = profile.get(
            "reasoning_effort_used", getattr(ai_service, "reasoning_effort", effort)
        )
        results[index] = (profile, model, effort, True)

    cache_rows = []
    for index, product in enumerate(products):
        profile, model, effort, should_cache = results[index]
        if should_cache:
            cache_rows.append(
                (
                    product["stable_id"],
                    product["profile_input_hash"],
                    model,
                    AI_PROFILE_PROMPT_VERSION,
                    effort,
                    AI_PROFILE_SCHEMA_VERSION,
                    profile,
                )
            )
        usage = profile.get("usage") or {}
        total_tokens += int(usage.get("total_tokens") or 0)
        total_latency_ms += int(profile.get("latency_ms") or 0)
        product["ai_profile"] = profile
        product["ai_profile_hash"] = sha256_json(profile)
        enrich_product_from_profile(product, profile)
    state.set_product_profile_cache_many(cache_rows)
    return {
        "ai_profile_calls": calls,
        "ai_profile_cache_hits": cache_hits,
        "ai_profiled_products": len(products),
        "ai_selected_model": getattr(ai_service, "model", DEFAULT_AI_MODEL)
        if products
        else None,
        "ai_reasoning_effort": getattr(
            ai_service, "reasoning_effort", DEFAULT_REASONING_EFFORT
        )
        if products
        else None,
        "ai_profile_tokens": total_tokens,
        "ai_profile_latency_ms": total_latency_ms,
        "ai_profile_concurrency": effective_concurrency if calls else 0,
    }


def run_profile_calls(live_items, ai_service, concurrency):
    if not live_items:
        return []
    if concurrency <= 1 or len(live_items) == 1:
        return [
            (index, product, model, effort, ai_service.profile_product(product))
            for index, product, model, effort in live_items
        ]

    completed = []
    total = len(live_items)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(ai_service.profile_product, product): (
                index,
                product,
                model,
                effort,
            )
            for index, product, model, effort in live_items
        }
        for future in as_completed(futures):
            index, product, model, effort = futures[future]
            completed.append((index, product, model, effort, future.result()))
            if len(completed) % 250 == 0 or len(completed) == total:
                print(f"AI profile: completed {len(completed)}/{total}", flush=True)
    return completed


def deterministic_profile(product):
    return {
        "canonical_brand": product.get("normalized_brand") or "",
        "product_kind": product.get("product_kind") or "retail_product",
        "product_family": " ".join(product.get("model_tokens") or [])
        or product.get("normalized_title", "")[:80],
        "normalized_model_reference": product.get("model_reference")
        or " ".join(product.get("model_tokens") or []),
        "model_tokens": product.get("model_tokens") or [],
        "variant_facts": product.get("variant_facts") or {},
        "identifiers": [
            {
                "type": item.get("family", ""),
                "value": item.get("norm", ""),
                "reliability": (product.get("identifier_reliability") or {}).get(
                    item.get("family"), "weak"
                ),
            }
            for item in product.get("identifiers", [])
        ],
        "confidence": 0.5,
        "warnings": ["deterministic_profile_used"],
    }


def enrich_product_from_profile(product, profile):
    if profile.get("canonical_brand") and not product.get("normalized_brand"):
        product["normalized_brand"] = profile["canonical_brand"]
        product["brand"] = product.get("brand") or profile["canonical_brand"]
    if profile.get("product_kind"):
        product["product_kind"] = profile["product_kind"]
    if profile.get("normalized_model_reference"):
        product["model_reference"] = profile["normalized_model_reference"]
    if profile.get("product_family"):
        product["family_key"] = build_family_key(
            product.get("normalized_brand")
            or product.get("brand")
            or profile.get("canonical_brand"),
            product.get("product_kind")
            or profile.get("product_kind")
            or "retail_product",
            product.get("model_reference") or profile.get("normalized_model_reference"),
            profile.get("product_family"),
        )
    model_tokens = sorted(
        set((product.get("model_tokens") or []) + (profile.get("model_tokens") or []))
    )
    if model_tokens:
        product["model_tokens"] = model_tokens
    variant_facts = {
        **(product.get("variant_facts") or {}),
        **normalize_profile_variant_facts(profile.get("variant_facts")),
    }
    product["variant_facts"] = variant_facts
    product["variant_signature"] = build_variant_signature(variant_facts)


def normalize_profile_variant_facts(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, list):
        return {}
    facts = {}
    for item in value:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        fact_value = str(item.get("value") or "").strip()
        if name and fact_value:
            facts[name] = fact_value
    return facts


def adjudicate_review_pairs(
    reviews,
    state,
    ai_service,
    max_items=None,
    refresh_cache=False,
    concurrency=None,
    batch_size=1,
):
    effective_concurrency = normalize_concurrency(concurrency)
    effective_batch_size = normalize_concurrency(batch_size)
    selected = list(reviews if max_items is None else reviews[:max_items])
    results = [None] * len(selected)
    live_items = []
    calls = 0
    cache_hits = 0
    failures = 0
    total_tokens = 0
    total_latency_ms = 0
    cache_requests = {}

    for index, item in enumerate(selected):
        model = getattr(ai_service, "model", DEFAULT_AI_MODEL)
        effort = getattr(ai_service, "reasoning_effort", DEFAULT_REASONING_EFFORT)
        pair_key = item.get("pair_key") or pair_key_from_products(
            item["left_product"], item["right_product"]
        )
        item["pair_key"] = pair_key
        left_hash = sha256_json(
            item["left_product"].get("ai_profile") or item["left_product"]
        )
        right_hash = sha256_json(
            item["right_product"].get("ai_profile") or item["right_product"]
        )
        cache_requests[index] = (
            pair_key,
            left_hash,
            right_hash,
            model,
            AI_PAIR_PROMPT_VERSION,
            effort,
            AI_PAIR_SCHEMA_VERSION,
        )

    pair_cache = (
        state.get_pair_judgement_cache_many(cache_requests.values())
        if not refresh_cache
        else {}
    )

    for index, item in enumerate(selected):
        model = getattr(ai_service, "model", DEFAULT_AI_MODEL)
        effort = getattr(ai_service, "reasoning_effort", DEFAULT_REASONING_EFFORT)
        pair_key, left_hash, right_hash, _model, _prompt, _effort, _schema = (
            cache_requests[index]
        )
        cached = pair_cache.get(cache_requests[index])
        if cached:
            judgement = cached
            cache_hits += 1
            results[index] = (
                item,
                judgement,
                model,
                effort,
                left_hash,
                right_hash,
                False,
                False,
            )
        elif ai_service and (
            hasattr(ai_service, "judge_pair") or hasattr(ai_service, "judge_pairs")
        ):
            live_items.append((index, item, model, effort, left_hash, right_hash))
        else:
            judgement = deterministic_pair_judgement(item)
            results[index] = (
                item,
                judgement,
                model,
                effort,
                left_hash,
                right_hash,
                False,
                False,
            )

    if live_items or cache_hits:
        print(
            f"AI adjudication: {cache_hits} cached, {len(live_items)} live pairs "
            f"(concurrency={effective_concurrency})",
            flush=True,
        )

    cache_buffer = []

    def flush_cache_buffer(force=False):
        if cache_buffer and (force or len(cache_buffer) >= 100):
            state.set_pair_judgement_cache_many(list(cache_buffer))
            cache_buffer.clear()

    def handle_live_result(result):
        nonlocal calls, failures
        index, item, model, effort, left_hash, right_hash, judgement, failed = result
        if failed:
            failures += 1
            results[index] = (
                item,
                judgement,
                model,
                effort,
                left_hash,
                right_hash,
                False,
                True,
            )
            return
        calls += 1
        model = judgement.get("model_used", getattr(ai_service, "model", model))
        effort = judgement.get(
            "reasoning_effort_used", getattr(ai_service, "reasoning_effort", effort)
        )
        results[index] = (
            item,
            judgement,
            model,
            effort,
            left_hash,
            right_hash,
            True,
            False,
        )
        cache_buffer.append(
            (
                item["pair_key"],
                left_hash,
                right_hash,
                model,
                AI_PAIR_PROMPT_VERSION,
                effort,
                AI_PAIR_SCHEMA_VERSION,
                judgement,
            )
        )
        flush_cache_buffer()

    run_judgement_calls(
        live_items,
        ai_service,
        effective_concurrency,
        effective_batch_size,
        on_result=handle_live_result,
    )
    flush_cache_buffer(force=True)

    enriched = []
    for (
        item,
        judgement,
        model,
        effort,
        left_hash,
        right_hash,
        should_cache,
        _failed,
    ) in results:
        usage = judgement.get("usage") or {}
        total_tokens += int(usage.get("total_tokens") or 0)
        total_latency_ms += int(judgement.get("latency_ms") or 0)
        enriched.append(
            enrich_review_item(
                item,
                judgement,
                judgement.get("model_used", model),
                judgement.get("reasoning_effort_used", effort),
            )
        )
    return enriched, {
        "ai_reviewed_pairs": len(enriched),
        "ai_judgement_calls": calls,
        "ai_judgement_api_requests": count_ai_api_requests(results),
        "ai_judgement_cache_hits": cache_hits,
        "ai_failures": failures,
        "ai_judgement_tokens": total_tokens,
        "ai_judgement_latency_ms": total_latency_ms,
        "ai_calls": calls,
        "ai_cache_hits": cache_hits,
        "ai_cache_hit_rate": round(cache_hits / (calls + cache_hits), 4)
        if calls + cache_hits
        else 0.0,
        "ai_schema_valid_rate": round((len(enriched) - failures) / len(enriched), 4)
        if enriched
        else None,
        "ai_concurrency": effective_concurrency if calls or failures else 0,
        "ai_batch_size": effective_batch_size if calls or failures else 0,
    }


def run_judgement_calls(
    live_items, ai_service, concurrency, batch_size=1, on_result=None
):
    if not live_items:
        return []

    def call(item):
        index, review_item, model, effort, left_hash, right_hash = item
        try:
            judgement = ai_service.judge_pair(review_item)
            return (
                index,
                review_item,
                model,
                effort,
                left_hash,
                right_hash,
                judgement,
                False,
            )
        except Exception as exc:
            return (
                index,
                review_item,
                model,
                effort,
                left_hash,
                right_hash,
                failed_pair_judgement(review_item, exc),
                True,
            )

    if hasattr(ai_service, "judge_pairs") and batch_size > 1 and len(live_items) > 1:
        return run_batched_judgement_calls(
            live_items,
            ai_service,
            concurrency,
            batch_size,
            call,
            on_result=on_result,
        )

    if concurrency <= 1 or len(live_items) == 1:
        completed = []
        for item in live_items:
            result = call(item)
            completed.append(result)
            if on_result:
                on_result(result)
        return completed

    completed = []
    total = len(live_items)
    completed_items = 0
    next_progress = 500
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(call, item): item for item in live_items}
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            completed_items += 1
            if on_result:
                on_result(result)
            if completed_items >= next_progress or completed_items == total:
                print(
                    f"AI adjudication: completed {completed_items}/{total}", flush=True
                )
                while next_progress <= completed_items:
                    next_progress += 500
    return completed


def run_batched_judgement_calls(
    live_items,
    ai_service,
    concurrency,
    batch_size,
    fallback_call,
    on_result=None,
):
    chunks = [
        live_items[index : index + batch_size]
        for index in range(0, len(live_items), batch_size)
    ]

    def call_chunk(chunk):
        try:
            judgements = ai_service.judge_pairs([item[1] for item in chunk])
            if isinstance(judgements, dict):
                by_key = judgements
            else:
                by_key = {
                    review_item.get("pair_key"): judgement
                    for (
                        _index,
                        review_item,
                        _model,
                        _effort,
                        _left_hash,
                        _right_hash,
                    ), judgement in zip(chunk, judgements)
                }
            results = []
            request_id = f"batch:{id(chunk)}"
            for item in chunk:
                index, review_item, model, effort, left_hash, right_hash = item
                judgement = by_key.get(review_item.get("pair_key"))
                if not judgement:
                    results.append(
                        (
                            index,
                            review_item,
                            model,
                            effort,
                            left_hash,
                            right_hash,
                            failed_pair_judgement(
                                review_item, RuntimeError("AI batch omitted pair")
                            ),
                            True,
                        )
                    )
                    continue
                judgement = dict(judgement)
                judgement.setdefault("api_request_id", request_id)
                results.append(
                    (
                        index,
                        review_item,
                        model,
                        effort,
                        left_hash,
                        right_hash,
                        judgement,
                        False,
                    )
                )
            return results
        except Exception:
            return [fallback_call(item) for item in chunk]

    if concurrency <= 1 or len(chunks) == 1:
        completed = []
        completed_items = 0
        next_progress = 500
        total = len(live_items)
        for chunk in chunks:
            for result in call_chunk(chunk):
                completed.append(result)
                completed_items += 1
                if on_result:
                    on_result(result)
                if completed_items >= next_progress or completed_items == total:
                    print(
                        f"AI adjudication: completed {completed_items}/{total}",
                        flush=True,
                    )
                    while next_progress <= completed_items:
                        next_progress += 500
        return completed

    completed = []
    completed_items = 0
    total = len(live_items)
    next_progress = 500
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(call_chunk, chunk): chunk for chunk in chunks}
        for future in as_completed(futures):
            chunk_results = future.result()
            completed.extend(chunk_results)
            completed_items += len(chunk_results)
            if on_result:
                for result in chunk_results:
                    on_result(result)
            if completed_items >= next_progress or completed_items == total:
                print(
                    f"AI adjudication: completed {completed_items}/{total}", flush=True
                )
                while next_progress <= completed_items:
                    next_progress += 500
    return completed


def count_ai_api_requests(results):
    request_ids = set()
    count = 0
    for row in results:
        if not row:
            continue
        (
            _item,
            judgement,
            _model,
            _effort,
            _left_hash,
            _right_hash,
            should_cache,
            _failed,
        ) = row
        if not should_cache:
            continue
        request_id = judgement.get("api_request_id")
        if request_id:
            request_ids.add(request_id)
        else:
            count += 1
    return count + len(request_ids)


def deterministic_pair_judgement(item):
    return {
        "relationship_type": "needs_review",
        "confidence": item.get("confidence", 0.75),
        "matched_attributes": [],
        "conflicts": item.get("conflicts", []),
        "variant_differences": [],
        "reason": "No AI service was provided; pair remains for manual review.",
        "recommended_human_action": "needs_research",
        "usage": {},
    }


def failed_pair_judgement(item, exc):
    return {
        "relationship_type": "needs_review",
        "confidence": item.get("confidence", 0.75),
        "matched_attributes": [],
        "conflicts": sorted(set((item.get("conflicts") or []) + ["ai_failure"])),
        "variant_differences": [],
        "reason": f"AI adjudication failed; keep this pair for human review. Error: {type(exc).__name__}",
        "recommended_human_action": "needs_research",
        "usage": {},
    }


def enrich_review_item(item, judgement, model, effort):
    relationship = judgement.get("relationship_type", "needs_review")
    enriched = {
        **item,
        "ai_relationship_type": relationship,
        "ai_decision": relationship_to_decision(relationship),
        "ai_confidence": float(
            judgement.get("confidence", item.get("confidence", 0.0))
        ),
        "matched_attributes": judgement.get("matched_attributes", []),
        "ai_conflicts": judgement.get("conflicts", []),
        "variant_differences": judgement.get("variant_differences", []),
        "reason": judgement.get("reason", ""),
        "recommended_human_action": judgement.get(
            "recommended_human_action", "needs_research"
        ),
        "model_used": model,
        "reasoning_effort_used": effort,
        "usage": judgement.get("usage", {}),
    }
    enriched["conflicts"] = sorted(
        set((item.get("conflicts") or []) + (judgement.get("conflicts") or []))
    )
    return enriched


def relationship_to_decision(relationship):
    if relationship == "exact_match":
        return "match"
    if relationship == "reject":
        return "reject"
    if relationship == "related_accessory_or_compatible":
        return "related"
    return "review"


def apply_ai_adjudication(result, ai_reviews, auto_threshold):
    promoted_edges = []
    family_edges = []
    related_edges = []
    blocked = 0
    promoted_keys = set()
    existing_exact = {
        tuple(sorted([edge["left_id"], edge["right_id"]]))
        for edge in result["accepted_edges"]
    }
    existing_family = {
        tuple(sorted([edge["left_id"], edge["right_id"]]))
        for edge in result["family_edges"]
    }
    existing_related = {
        tuple(sorted([edge["left_id"], edge["right_id"]]))
        for edge in result.get("related_edges", [])
    }
    for item in ai_reviews:
        item_key = tuple(sorted([item["left_id"], item["right_id"]]))
        if can_promote_ai_match(item, auto_threshold):
            edge = ai_edge(item, "exact_match")
            if item_key not in existing_exact:
                promoted_edges.append(edge)
            if item_key not in existing_family:
                family_edges.append(edge)
            promoted_keys.add(item_key)
            item["ai_applied_to_cluster"] = True
        elif (
            item.get("ai_relationship_type") == "same_family"
            and item.get("ai_confidence", 0.0) >= 0.75
        ):
            if item_key not in existing_family:
                family_edges.append(ai_edge(item, "same_family"))
            item["ai_applied_to_family"] = True
        elif (
            item.get("ai_relationship_type") == "related_accessory_or_compatible"
            and item.get("ai_confidence", 0.0) >= 0.75
        ):
            if item_key not in existing_related:
                related_edges.append(ai_edge(item, "related_accessory_or_compatible"))
            item["ai_applied_to_related"] = True
        elif item.get("ai_relationship_type") == "exact_match":
            blocked += 1
    if promoted_edges or family_edges or related_edges:
        result["accepted_edges"].extend(promoted_edges)
        result["family_edges"].extend(family_edges)
        result["related_edges"].extend(related_edges)
        result["manual_review"] = [
            item
            for item in result["manual_review"]
            if tuple(sorted([item["left_id"], item["right_id"]])) not in promoted_keys
        ]
        result["clusters"] = build_clusters(
            result["products_by_id"], result["accepted_edges"]
        )
        result["families"] = build_families(
            result["products_by_id"], result["family_edges"]
        )
        result["related_products"] = result["related_edges"]
        result["summary"].update(
            {
                "accepted_edges": len(result["accepted_edges"]),
                "review_edges": len(result["manual_review"]),
                "clusters": len(result["clusters"]),
                "family_clusters": len(result["families"]),
                "related_edges": len(result["related_edges"]),
            }
        )
    return {
        "ai_promoted_edges": len(promoted_edges),
        "ai_family_edges": len(
            [
                edge
                for edge in family_edges
                if edge.get("relationship_type") == "same_family"
            ]
        ),
        "ai_related_edges": len(related_edges),
        "ai_blocked_promotions": blocked,
    }


def can_promote_ai_match(item, auto_threshold=0.92):
    if item.get("ai_relationship_type") != "exact_match":
        return False
    if float(item.get("ai_confidence", 0.0)) < auto_threshold:
        return False
    ai_conflicts = set(item.get("ai_conflicts") or [])
    rule_conflicts = set(item.get("conflicts") or []) - {
        "model_conflict",
        "tier_conflict",
        "sku_mismatch",
    }
    variant_differences = set(item.get("variant_differences") or [])
    return not (
        (ai_conflicts & AI_EXACT_PROMOTION_BLOCKING_CONFLICTS)
        or (rule_conflicts & AI_EXACT_PROMOTION_BLOCKING_CONFLICTS)
        or variant_differences
    )


def ai_edge(item, relationship_type):
    decision = (
        "match"
        if relationship_type == "exact_match"
        else (
            "related"
            if relationship_type == "related_accessory_or_compatible"
            else "review"
        )
    )
    return {
        "left_id": item["left_id"],
        "right_id": item["right_id"],
        "left_shop": item.get("left_shop"),
        "right_shop": item.get("right_shop"),
        "decision": decision,
        "confidence": round(float(item.get("ai_confidence", 0.0)), 4),
        "method": "embedding_ai",
        "relationship_type": relationship_type,
        "evidence": {
            **(item.get("evidence") or {}),
            "ai_reason": item.get("reason"),
            "ai_matched_attributes": item.get("matched_attributes", []),
            "model_used": item.get("model_used"),
            "reasoning_effort_used": item.get("reasoning_effort_used"),
        },
        "conflicts": []
        if relationship_type == "exact_match"
        else item.get("conflicts", []),
        "left_product": item.get("left_product"),
        "right_product": item.get("right_product"),
    }


def compute_input_fingerprint(input_root, catalog):
    root = Path(input_root)
    files = {
        str(path.relative_to(root)): file_hash(path)
        for path in discover_shop_files(root).values()
    }
    return sha256_json({"files": files, "summary": catalog.summary})


def normalize_max_ai_pairs(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() == "all":
        return None
    return int(value)


def normalize_concurrency(value):
    try:
        return max(1, int(value or 1))
    except (TypeError, ValueError):
        return 1


def reset_local_cache(output_root, state_db, embedding_cache):
    state_path = Path(output_root) / state_db
    embedding_path = Path(output_root) / embedding_cache
    if state_path.exists():
        state_path.unlink()
    if embedding_path.exists() and embedding_path.is_dir():
        shutil.rmtree(embedding_path)


def build_unmatched_products(products, result):
    touched = set()
    for collection in [
        result.get("accepted_edges", []),
        result.get("family_edges", []),
        result.get("related_edges", []),
    ]:
        for item in collection:
            if item.get("left_id"):
                touched.add(item["left_id"])
            if item.get("right_id"):
                touched.add(item["right_id"])
    unmatched = []
    for product in products:
        product_id = product.get("stable_id") or product.get("id")
        if not product_id or product_id in touched:
            continue
        slim = {
            "id": product_id,
            "stable_id": product_id,
            "shop": product.get("shop"),
            "url": product.get("url"),
            "title": product.get("title"),
            "brand": product.get("brand"),
            "sku": product.get("sku"),
            "price": product.get("price"),
            "stock_status": product.get("stock_status"),
            "product_kind": product.get("product_kind"),
            "family_key": product.get("family_key"),
            "model_reference": product.get("model_reference"),
            "source_quality": product.get("source_quality"),
            "unmatched_reason": "no_cross_shop_candidate",
        }
        unmatched.append(slim)
    return sorted(
        unmatched, key=lambda item: (str(item.get("shop")), str(item.get("title")))
    )


def normalize_list_option(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def default_embedding_summary(enabled, model, device):
    return {
        "embedding_enabled": bool(enabled),
        "embedding_model": model if enabled else None,
        "embedding_device": device if enabled else None,
        "embedding_rebuilt": 0,
        "embedding_reused": 0,
        "embedding_candidate_pairs": 0,
        "embedding_backend": None,
        "embedding_skipped_blocks": 0,
        "embedding_vector_count": 0,
        "embedding_duration_ms": 0,
        "embedding_ann_backend": None,
    }


def _build_ai_service(ai_provider, ai_concurrency=1, openai_model=None):
    """Instantiate the right AI service based on the requested provider."""
    if ai_provider == "ollama":
        from .ai import OllamaAI

        return OllamaAI(concurrency=ai_concurrency)
    if ai_provider == "openai":
        from .ai import ChatGPTAI

        return ChatGPTAI(model=openai_model, concurrency=ai_concurrency)
    # Default: azure
    from .ai import AzureMaximumAI

    return AzureMaximumAI()


def default_ai_summary(enabled, mode):
    return {
        "ai_enabled": enabled,
        "ai_mode": mode if enabled else None,
        "ai_selected_model": None,
        "ai_reasoning_effort": None,
        "ai_profile_calls": 0,
        "ai_profile_cache_hits": 0,
        "ai_profiled_products": 0,
        "ai_profile_tokens": 0,
        "ai_profile_latency_ms": 0,
        "ai_reviewed_pairs": 0,
        "ai_judgement_calls": 0,
        "ai_judgement_cache_hits": 0,
        "ai_judgement_tokens": 0,
        "ai_judgement_latency_ms": 0,
        "ai_calls": 0,
        "ai_cache_hits": 0,
        "ai_cache_hit_rate": 0.0,
        "ai_failures": 0,
        "ai_total_tokens": 0,
        "ai_schema_valid_rate": None,
        "ai_benchmark_sample_size": 0,
        "ai_promoted_edges": 0,
        "ai_family_edges": 0,
        "ai_related_edges": 0,
        "ai_blocked_promotions": 0,
    }
