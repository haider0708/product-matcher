import json
import threading
import time
from pathlib import Path

import pytest

from product_matcher.ai import (
    AzureAIConfig,
    AzureMaximumAI,
    AzureOpenAITransport,
    PAIR_JUDGEMENT_SCHEMA,
    StructuredAIResult,
    UnsupportedReasoningEffort,
)
from product_matcher.ingest import load_retail_catalog
from product_matcher.matching import ProductMatcher, score_pair
from product_matcher.preflight import run_preflight
from product_matcher.runner import adjudicate_review_pairs, run_matcher
from product_matcher.state import MatcherState


def write_shop(root, shop, products):
    shop_dir = Path(root) / shop
    shop_dir.mkdir(parents=True, exist_ok=True)
    (shop_dir / "products_detailed.json").write_text(
        json.dumps(products, ensure_ascii=False),
        encoding="utf-8",
    )


def product(shop, title, sku=None, brand=None, url=None, **extra):
    safe = (sku or title or "product").replace(" ", "-").replace("/", "-")
    value = {
        "shop": shop,
        "url": url or f"https://{shop}.test/{safe}",
        "title": title,
        "sku": sku,
        "brand": brand,
        "price": extra.pop("price", 1000),
        "top_category": extra.pop("top_category", "ignored-category"),
        "low_category": extra.pop("low_category", "ignored-low"),
        "overview": extra.pop("overview", ""),
        "specifications": extra.pop("specifications", {}),
    }
    value.update(extra)
    return value


class FakeMaximumAI:
    def __init__(self):
        self.profile_calls = []
        self.judgement_calls = []

    def profile_product(self, product):
        self.profile_calls.append(product["stable_id"])
        title = product.get("normalized_title") or ""
        return {
            "canonical_brand": product.get("normalized_brand") or ("focus" if "focus" in title else ""),
            "product_kind": "retail_product",
            "product_family": " ".join(product.get("model_tokens", [])[:2]) or title[:40],
            "model_tokens": product.get("model_tokens", []),
            "variant_facts": product.get("variant_facts", {}),
            "confidence": 0.9,
            "warnings": [],
        }

    def judge_pair(self, item):
        self.judgement_calls.append(item["pair_key"])
        return {
            "relationship_type": "exact_match",
            "confidence": 0.96,
            "matched_attributes": ["model", "title"],
            "conflicts": [],
            "reason": "Fake AI sees the same model and variant facts.",
            "recommended_human_action": "accept_exact",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }


class BatchJudgementAI:
    model = "batch-model"
    reasoning_effort = "xhigh"

    def __init__(self):
        self.batch_sizes = []

    def judge_pairs(self, items):
        self.batch_sizes.append(len(items))
        return [
            {
                "relationship_type": "same_family",
                "confidence": 0.91,
                "matched_attributes": ["batch"],
                "conflicts": [],
                "variant_differences": ["capacity"],
                "reason": "Batch fake judgement.",
                "recommended_human_action": "same_family",
                "model_used": self.model,
                "reasoning_effort_used": self.reasoning_effort,
                "usage": {"total_tokens": 3},
                "latency_ms": 10,
            }
            for _item in items
        ]


def test_load_retail_catalog_merges_duplicate_urls_and_rescues_slug_titles(tmp_path):
    same_url = "https://shopa.test/p/climatiseur-focus-fc-12ch"
    write_shop(
        tmp_path,
        "shopa",
        [
            {"url": same_url, "price": "999"},
            product(
                "shopa",
                "Climatiseur Focus FC-12CH 12000 BTU Blanc",
                "FC-12CH",
                "Focus",
                url=same_url,
                specifications={"Capacite": "12000 BTU"},
            ),
            {"url": "https://shopa.test/refrigerateur-telefunken-frig-tlf240np-blanc/"},
            {"url": "https://shopa.test/marque/focus/"},
        ],
    )

    catalog = load_retail_catalog(tmp_path)

    titles = {item["normalized_title"] for item in catalog.products}
    assert catalog.summary["raw_rows"] == 4
    assert catalog.summary["canonical_products"] == 2
    assert catalog.summary["duplicate_rows_merged"] == 1
    assert catalog.summary["non_product_or_error"] == 1
    assert "refrigerateur telefunken frig tlf240np blanc" in titles
    rich = next(item for item in catalog.products if item["normalized_sku"] == "FC12CH")
    assert rich["title"] == "Climatiseur Focus FC-12CH 12000 BTU Blanc"
    assert rich["duplicate_group_size"] == 2


def test_shop_identifier_reliability_blocks_dirty_sku_auto_match(tmp_path):
    dirty_rows = [
        product("try_and_buy", f"Different Product {index}", "SHARED-SKU", "BrandX")
        for index in range(6)
    ]
    write_shop(tmp_path, "try_and_buy", dirty_rows)
    write_shop(
        tmp_path,
        "clean_shop",
        [product("clean_shop", "Unrelated Clean Product", "SHARED-SKU", "BrandX")],
    )

    catalog = load_retail_catalog(tmp_path)
    assert catalog.shop_reliability["try_and_buy"]["sku_reliability"] == "unsafe_as_primary_identifier"

    left = next(item for item in catalog.products if item["shop"] == "try_and_buy")
    right = next(item for item in catalog.products if item["shop"] == "clean_shop")
    result = score_pair(left, right)

    assert result.decision != "match"
    assert "untrusted_sku" in result.conflicts


def test_candidate_generation_uses_no_category_gate_for_model_and_title_matches(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [
            product(
                "shopa",
                "Refrigerateur Samsung RT42CG6400S9 415L Nofrost Inox",
                "LOCAL-A",
                "Samsung",
                top_category="Electromenager",
            ),
            product(
                "shopa",
                "Climatiseur Focus FC-12CH 12000 BTU Blanc",
                None,
                None,
                top_category="Air",
            ),
        ],
    )
    write_shop(
        tmp_path,
        "shopb",
        [
            product(
                "shopb",
                "Samsung RT42CG6400S9 Fridge 415 Litres Silver",
                "OTHER-B",
                "Samsung",
                top_category="Totally Different",
            ),
            product(
                "shopb",
                "Focus FC-12CH Climatiseur 12000 BTU",
                None,
                "Focus",
                top_category="Different Again",
            ),
        ],
    )

    catalog = load_retail_catalog(tmp_path)
    matcher = ProductMatcher(max_candidate_pairs=1000)
    pairs = matcher.generate_candidate_pairs(catalog.products)
    pair_keys = {tuple(sorted([pair.left_id, pair.right_id])): pair for pair in pairs}

    samsung = tuple(
        sorted(
            [
                next(item["stable_id"] for item in catalog.products if "rt42cg6400s9" in item["normalized_title"] and item["shop"] == "shopa"),
                next(item["stable_id"] for item in catalog.products if "rt42cg6400s9" in item["normalized_title"] and item["shop"] == "shopb"),
            ]
        )
    )
    focus = tuple(
        sorted(
            [
                next(item["stable_id"] for item in catalog.products if "fc 12ch" in item["normalized_title"] and item["shop"] == "shopa"),
                next(item["stable_id"] for item in catalog.products if "fc 12ch" in item["normalized_title"] and item["shop"] == "shopb"),
            ]
        )
    )

    assert samsung in pair_keys
    assert focus in pair_keys
    assert "category" not in json.dumps(pair_keys[samsung].evidence).lower()
    assert pair_keys[focus].source in {"model_token", "rare_token", "title_fingerprint"}


def test_candidate_limit_keeps_strong_identifier_pairs_before_noisy_pairs(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [product("shopa", "Completely Different Local Name Alpha", "SHARED-123", "Focus")],
    )
    write_shop(
        tmp_path,
        "shopb",
        [product("shopb", "Another Different Local Name Beta", "SHARED-123", "Focus")],
    )
    write_shop(
        tmp_path,
        "shopc",
        [product("shopc", "Noisy Retail Product UltraWidget 9000", None, "BrandC")],
    )
    write_shop(
        tmp_path,
        "shopd",
        [product("shopd", "UltraWidget 9000 Retail Product", None, "BrandD")],
    )

    catalog = load_retail_catalog(tmp_path)
    result = ProductMatcher(
        max_candidate_pairs=1,
        max_bucket_size=10,
        retrievers="identifiers,title,lsh",
    ).match(catalog.products)

    assert result["summary"]["candidate_pairs"] == 1
    assert result["summary"]["candidate_pair_limit_reached"] is True
    assert result["summary"]["candidate_pairs_skipped"] >= 1
    assert result["candidate_edges"][0]["evidence"]["candidate_source"] == "sku"


def test_maximum_ai_profiles_all_products_and_incremental_reuses_cache(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [product("shopa", "Climatiseur Focus FC-12CH 12000 BTU Blanc", "A-1", "Focus")],
    )
    write_shop(
        tmp_path,
        "shopb",
        [product("shopb", "Focus FC-12CH Climatiseur 12000 BTU Blanc", "B-1", "Focus")],
    )

    first_ai = FakeMaximumAI()
    first_summary = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=first_ai,
        max_ai_pairs="all",
    )

    second_ai = FakeMaximumAI()
    second_summary = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=second_ai,
        max_ai_pairs="all",
        incremental=True,
    )

    assert first_summary["products_loaded"] == 2
    assert first_summary["ai_profile_calls"] == 2
    assert first_summary["ai_judgement_calls"] >= 1
    assert first_summary["ai_total_tokens"] >= 15
    assert len(first_ai.profile_calls) == 2
    assert first_ai.judgement_calls
    assert second_summary["incremental_cache_hit"] is True
    assert second_summary["ai_profile_calls"] == 0
    assert second_summary["ai_judgement_calls"] == 0
    assert second_ai.profile_calls == []
    assert second_ai.judgement_calls == []
    assert (tmp_path / "product_clusters.json").exists()
    assert (tmp_path / "manual_review_queue_ai.json").exists()


class FakeAzureTransport:
    def __init__(self):
        self.calls = []

    def create_structured(self, *, deployment, effort, system_prompt, user_payload, schema):
        self.calls.append((deployment, effort, schema["name"]))
        if deployment == "invalid-schema":
            return StructuredAIResult({"confidence": 0.5}, latency_ms=1, usage={})
        if deployment == "fast-high" and effort == "xhigh":
            raise UnsupportedReasoningEffort("xhigh is unsupported for this deployment")
        latency = 80 if deployment == "slow-xhigh" else 10
        if schema["name"] == "retail_product_profile":
            return StructuredAIResult(
                {
                    "canonical_brand": "Focus",
                    "product_kind": "air_conditioner",
                    "product_family": "Focus FC-12CH",
                    "normalized_model_reference": "FC-12CH",
                    "model_tokens": ["fc12ch"],
                    "variant_facts": [
                        {"name": "capacity", "value": "12000 BTU", "confidence": 0.9, "raw_text": "12000 BTU"}
                    ],
                    "identifiers": [{"type": "sku", "value": "FC-12CH", "reliability": "primary"}],
                    "confidence": 0.95,
                    "warnings": [],
                },
                latency_ms=latency,
                usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            )
        return StructuredAIResult(
            {
                "relationship_type": "exact_match",
                "confidence": 0.94,
                "matched_attributes": ["brand", "model"],
                "conflicts": [],
                "variant_differences": [],
                "reason": "Same brand and model.",
                "recommended_human_action": "accept_exact",
            },
            latency_ms=latency,
            usage={"input_tokens": 20, "output_tokens": 7, "total_tokens": 27},
        )


def test_azure_maximum_ai_benchmarks_fastest_passing_model_and_falls_back_to_high():
    transport = FakeAzureTransport()
    ai = AzureMaximumAI(
        config=AzureAIConfig(
            endpoint="https://example.test",
            api_key="secret",
            deployments=["invalid-schema", "slow-xhigh", "fast-high"],
        ),
        transport=transport,
    )

    benchmark = ai.benchmark_products(
        [
            {
                "stable_id": "shop:url:1",
                "shop": "shop",
                "title": "Climatiseur Focus FC-12CH 12000 BTU",
                "brand": "Focus",
                "sku": "FC-12CH",
            }
        ],
        sample_size=1,
    )
    judgement = ai.judge_pair(
        {
            "pair_key": "pair:test",
            "left_product": {"title": "Climatiseur Focus FC-12CH", "brand": "Focus"},
            "right_product": {"title": "Focus FC-12CH Climatiseur", "brand": "Focus"},
            "conflicts": [],
            "evidence": {},
        }
    )

    assert benchmark["selected_model"] == "fast-high"
    assert benchmark["selected_reasoning_effort"] == "high"
    assert ai.model == "fast-high"
    assert ai.reasoning_effort == "high"
    assert ("fast-high", "xhigh", "retail_product_profile") in transport.calls
    assert ("fast-high", "high", "retail_product_profile") in transport.calls
    assert judgement["relationship_type"] == "exact_match"
    assert judgement["model_used"] == "fast-high"
    assert judgement["reasoning_effort_used"] == "high"
    assert judgement["usage"]["total_tokens"] == 27


def test_azure_benchmark_retries_transient_profile_failures():
    class FlakyTransport(FakeAzureTransport):
        def __init__(self):
            super().__init__()
            self.failures_left = 1

        def create_structured(self, *, deployment, effort, system_prompt, user_payload, schema):
            if deployment == "flaky-xhigh" and schema["name"] == "retail_product_profile" and self.failures_left:
                self.failures_left -= 1
                raise RuntimeError("temporary upstream hiccup")
            return super().create_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )

    transport = FlakyTransport()
    ai = AzureMaximumAI(
        config=AzureAIConfig(
            endpoint="https://example.test",
            api_key="secret",
            deployments=["flaky-xhigh"],
        ),
        transport=transport,
    )

    benchmark = ai.benchmark_products(
        [
            {
                "stable_id": "shop:url:1",
                "shop": "shop",
                "title": "Climatiseur Focus FC-12CH 12000 BTU",
                "brand": "Focus",
                "sku": "FC-12CH",
            }
        ],
        sample_size=1,
    )

    assert benchmark["selected_model"] == "flaky-xhigh"
    assert benchmark["models"][0]["eligible"] is True
    assert transport.failures_left == 0


def test_azure_pair_judgement_retries_transient_failures():
    class FlakyPairTransport(FakeAzureTransport):
        def __init__(self):
            super().__init__()
            self.failures_left = 1

        def create_structured(self, *, deployment, effort, system_prompt, user_payload, schema):
            if deployment == "flaky-pair" and schema["name"] == "product_pair_judgement" and self.failures_left:
                self.failures_left -= 1
                raise RuntimeError("temporary pair hiccup")
            return super().create_structured(
                deployment=deployment,
                effort=effort,
                system_prompt=system_prompt,
                user_payload=user_payload,
                schema=schema,
            )

    transport = FlakyPairTransport()
    ai = AzureMaximumAI(
        config=AzureAIConfig(
            endpoint="https://example.test",
            api_key="secret",
            deployments=["flaky-pair"],
        ),
        transport=transport,
        model="flaky-pair",
    )

    judgement = ai.judge_pair(
        {
            "pair_key": "pair:test",
            "left_product": {"title": "Climatiseur Focus FC-12CH", "brand": "Focus"},
            "right_product": {"title": "Focus FC-12CH Climatiseur", "brand": "Focus"},
            "conflicts": [],
            "evidence": {},
        }
    )

    assert judgement["relationship_type"] == "exact_match"
    assert transport.failures_left == 0


def test_openai_compatible_transport_prefers_chat_structured_over_responses():
    class FakeMessage:
        content = json.dumps(
            {
                "relationship_type": "needs_review",
                "confidence": 0.8,
                "matched_attributes": [],
                "conflicts": [],
                "variant_differences": [],
                "reason": "Compatible endpoint used chat completions.",
                "recommended_human_action": "needs_research",
            }
        )

    class FakeChoice:
        message = FakeMessage()

    class FakeChatResponse:
        choices = [FakeChoice()]
        usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}

    transport = AzureOpenAITransport(
        AzureAIConfig(
            endpoint="https://aipilot.example/openai/v1",
            api_key="secret",
            deployments=["gpt-5.5-1"],
            use_openai_base_url=True,
        )
    )
    calls = {"responses": 0, "chat": 0}

    def responses_call(**_kwargs):
        calls["responses"] += 1
        raise AssertionError("Responses should not be used for OpenAI-compatible launchers")

    def chat_call(**_kwargs):
        calls["chat"] += 1
        return FakeChatResponse()

    transport._create_responses_structured = responses_call
    transport._create_chat_structured = chat_call

    result = transport.create_structured(
        deployment="gpt-5.5-1",
        effort="xhigh",
        system_prompt="system",
        user_payload={"pair": "demo"},
        schema=PAIR_JUDGEMENT_SCHEMA,
    )

    assert result.payload["relationship_type"] == "needs_review"
    assert calls == {"responses": 0, "chat": 1}


class ExhaustiveFakeAI:
    def __init__(self, relationship_type="exact_match", confidence=0.96):
        self.profile_calls = []
        self.judgement_calls = []
        self.relationship_type = relationship_type
        self.confidence = confidence

    def profile_product(self, product):
        self.profile_calls.append(product["stable_id"])
        title = product.get("normalized_title") or ""
        if "iphone" in title or "a3102" in title:
            return {
                "canonical_brand": "apple",
                "product_kind": "smartphone",
                "product_family": "apple iphone 15 pro",
                "normalized_model_reference": "iphone 15 pro",
                "model_tokens": ["iphone15pro", "a3102"],
                "variant_facts": [
                    {"name": "storage_gb", "value": "128", "confidence": 0.94, "raw_text": "128Go"},
                    {"name": "color", "value": "titane naturel", "confidence": 0.88, "raw_text": "Natural Titanium"},
                ],
                "identifiers": [],
                "confidence": 0.95,
                "warnings": [],
                "usage": {"total_tokens": 11},
            }
        return {
            "canonical_brand": product.get("normalized_brand") or "",
            "product_kind": "retail_product",
            "product_family": product.get("normalized_title", "")[:60],
            "normalized_model_reference": " ".join(product.get("model_tokens", [])),
            "model_tokens": product.get("model_tokens", []),
            "variant_facts": [],
            "identifiers": [],
            "confidence": 0.8,
            "warnings": [],
            "usage": {"total_tokens": 7},
        }

    def judge_pair(self, item):
        self.judgement_calls.append(item["pair_key"])
        action = "accept_exact" if self.relationship_type == "exact_match" else "needs_research"
        return {
            "relationship_type": self.relationship_type,
            "confidence": self.confidence,
            "matched_attributes": ["ai_profile_family", "storage"],
            "conflicts": [],
            "variant_differences": [],
            "reason": "Fake exhaustive AI judgement.",
            "recommended_human_action": action,
            "usage": {"total_tokens": 19},
        }


class ConcurrentTrackingAI(ExhaustiveFakeAI):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.active_profiles = 0
        self.active_judgements = 0
        self.max_active_profiles = 0
        self.max_active_judgements = 0

    def profile_product(self, product):
        with self.lock:
            self.active_profiles += 1
            self.max_active_profiles = max(self.max_active_profiles, self.active_profiles)
        try:
            time.sleep(0.03)
            return super().profile_product(product)
        finally:
            with self.lock:
                self.active_profiles -= 1

    def judge_pair(self, item):
        with self.lock:
            self.active_judgements += 1
            self.max_active_judgements = max(self.max_active_judgements, self.active_judgements)
        try:
            time.sleep(0.03)
            return super().judge_pair(item)
        finally:
            with self.lock:
                self.active_judgements -= 1


def test_canonical_products_include_exhaustive_profile_fields(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [
            product(
                "shopa",
                "Climatiseur Focus FC-12CH 12000 BTU Blanc",
                "FC-12CH",
                "Focus",
                availability="En stock",
                specifications={"Code EAN": "6191234567890", "Capacite": "12000 BTU"},
            )
        ],
    )

    item = load_retail_catalog(tmp_path).products[0]

    assert item["stock_status"] == "in_stock"
    assert item["product_kind"] == "air_conditioner"
    assert item["model_reference"] == "fc12ch"
    assert item["family_key"]
    assert item["variant_signature"]
    assert item["identifier_reliability"]["sku"] == "trusted"
    assert item["source_quality"]["title"] == "field"
    assert item["evidence_trace"]["duplicate_group_size"] == 1
    assert any(identifier["family"] == "barcode" for identifier in item["identifiers"])


def test_exhaustive_retrieval_uses_ai_profile_keys_for_different_name_and_sku(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [product("shopa", "Apple iPhone 15 Pro 128Go Titane naturel", "LOCAL-A", None)],
    )
    write_shop(
        tmp_path,
        "shopb",
        [product("shopb", "Smartphone Apple A3102 128 GB Natural Titanium", "LOCAL-B", None)],
    )

    summary = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=ExhaustiveFakeAI(),
        recall_mode="exhaustive",
        retrievers="identifiers,title,lsh,ai-profile",
        export_candidates=True,
        max_ai_pairs="all",
    )
    candidate_lines = (tmp_path / "candidate_pairs.jsonl").read_text(encoding="utf-8").splitlines()
    clusters = json.loads((tmp_path / "product_clusters.json").read_text(encoding="utf-8"))

    assert summary["recall_mode"] == "exhaustive"
    assert summary["candidate_pairs"] >= 1
    assert any("ai_profile" in line for line in candidate_lines)
    assert len(clusters) == 1
    assert clusters[0]["match_method"] == "embedding_ai"


def test_related_ai_decision_exports_related_products_without_exact_cluster(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [product("shopa", "Imprimante Canon Pixma G3410", "CANON-G3410", "Canon")],
    )
    write_shop(
        tmp_path,
        "shopb",
        [product("shopb", "Bouteille Encre Canon GI-490 Noir compatible G3410", "GI-490-BK", "Canon")],
    )

    run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=ExhaustiveFakeAI("related_accessory_or_compatible", 0.93),
        recall_mode="exhaustive",
        retrievers="identifiers,title,lsh,ai-profile",
        max_ai_pairs="all",
    )

    clusters = json.loads((tmp_path / "product_clusters.json").read_text(encoding="utf-8"))
    related = json.loads((tmp_path / "related_products.json").read_text(encoding="utf-8"))

    assert clusters == []
    assert len(related) == 1
    assert related[0]["relationship_type"] == "related_accessory_or_compatible"


def test_unmatched_products_export_and_incremental_added_product_reuses_ai_cache(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [
            product("shopa", "Apple iPhone 15 Pro 128Go Titane naturel", "LOCAL-A", None),
            product("shopa", "Produit Unique Shop A Sans Equivalent", "UNIQUE-A", "BrandA"),
        ],
    )
    write_shop(
        tmp_path,
        "shopb",
        [product("shopb", "Smartphone Apple A3102 128 GB Natural Titanium", "LOCAL-B", None)],
    )

    first_ai = ExhaustiveFakeAI()
    first = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=first_ai,
        recall_mode="exhaustive",
        retrievers="identifiers,title,lsh,ai-profile",
        max_ai_pairs="all",
    )

    write_shop(
        tmp_path,
        "shopc",
        [product("shopc", "Produit Unique Shop C Sans Equivalent", "UNIQUE-C", "BrandC")],
    )

    second_ai = ExhaustiveFakeAI()
    second = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=second_ai,
        recall_mode="exhaustive",
        retrievers="identifiers,title,lsh,ai-profile",
        max_ai_pairs="all",
        incremental=True,
    )
    unmatched = json.loads((tmp_path / "unmatched_products.json").read_text(encoding="utf-8"))

    assert first["ai_profile_calls"] == 3
    assert second["ai_profile_calls"] == 1
    assert second["ai_profile_cache_hits"] == 3
    assert second["unmatched_products"] >= 2
    assert any(item["shop"] == "shopc" for item in unmatched)


def test_preflight_reports_runtime_readiness_without_leaking_secrets(tmp_path, monkeypatch):
    write_shop(tmp_path, "shopa", [product("shopa", "Climatiseur Focus FC-12CH", "FC-12CH", "Focus")])
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "super-secret-key")
    monkeypatch.setenv("AIPILOT_OPENAI_BASE_URL", "https://example.test/openai")

    report = run_preflight(
        input_root=tmp_path,
        use_ai=True,
        use_embeddings=True,
        ann_backends="faiss,hnsw,sklearn",
    )
    serialized = json.dumps(report, ensure_ascii=False)

    assert report["ok"] is True
    assert report["input"]["shop_count"] == 1
    assert report["input"]["raw_rows"] == 1
    assert report["azure"]["api_key_present"] is True
    assert report["azure"]["endpoint_present"] is True
    assert report["dependencies"]["openai"] is True
    assert report["dependencies"]["sentence_transformers"] is True
    assert "super-secret-key" not in serialized


def test_run_matcher_fails_fast_when_no_shop_files(tmp_path):
    with pytest.raises(RuntimeError, match="No retail shop product files"):
        run_matcher(input_root=tmp_path / "missing", output_root=tmp_path)


def test_maximum_ai_uses_requested_concurrency_for_profiles_and_pairs(tmp_path):
    write_shop(
        tmp_path,
        "shopa",
        [
            product("shopa", "Apple iPhone 15 Pro 128Go Titane naturel", "A-1", None),
            product("shopa", "Apple iPhone 15 Pro 256Go Titane naturel", "A-2", None),
        ],
    )
    write_shop(
        tmp_path,
        "shopb",
        [
            product("shopb", "Smartphone Apple A3102 128 GB Natural Titanium", "B-1", None),
            product("shopb", "Smartphone Apple A3102 256 GB Natural Titanium", "B-2", None),
        ],
    )
    ai = ConcurrentTrackingAI()

    summary = run_matcher(
        input_root=tmp_path,
        output_root=tmp_path,
        use_ai=True,
        ai_mode="maximum",
        ai_service=ai,
        recall_mode="exhaustive",
        retrievers="identifiers,title,lsh,ai-profile",
        max_ai_pairs="all",
        ai_concurrency=3,
    )

    assert summary["ai_concurrency"] == 3
    assert summary["ai_profile_concurrency"] == 3
    assert ai.max_active_profiles > 1
    assert ai.max_active_judgements > 1


def test_ai_adjudication_batches_live_pairs(tmp_path):
    state = MatcherState(tmp_path / "matcher_state.sqlite")
    reviews = [
        {
            "pair_key": f"pair-{index}",
            "left_id": f"a:{index}",
            "right_id": f"b:{index}",
            "left_product": {"shop": "a", "title": f"Left {index}", "url": f"https://a.test/{index}"},
            "right_product": {"shop": "b", "title": f"Right {index}", "url": f"https://b.test/{index}"},
            "confidence": 0.8,
            "conflicts": [],
            "evidence": {},
        }
        for index in range(5)
    ]
    ai = BatchJudgementAI()

    enriched, summary = adjudicate_review_pairs(
        reviews,
        state,
        ai,
        max_items=None,
        concurrency=1,
        batch_size=2,
    )

    assert ai.batch_sizes == [2, 2, 1]
    assert len(enriched) == 5
    assert summary["ai_reviewed_pairs"] == 5
    assert summary["ai_judgement_calls"] == 5
    assert summary["ai_judgement_api_requests"] == 3
    assert summary["ai_judgement_tokens"] == 15
