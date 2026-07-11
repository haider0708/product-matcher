import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from product_matcher.ai import (
    DEFAULT_AZURE_DEPLOYMENTS,
    AzureReviewAssist,
    UnsupportedReasoningEffort,
    benchmark_models,
    has_strong_same_sku_evidence,
    load_azure_ai_config,
    normalize_cached_review_item,
    violates_review_policy,
    validate_pair_judgement,
)
from product_matcher.normalization import normalize_sku
from product_matcher.runner import run_matcher
from product_matcher.runner import ai_promoted_edge, can_promote_ai_match


VALID_JUDGEMENT = {
    "relationship_type": "needs_review",
    "confidence": 0.81,
    "matched_attributes": ["brand"],
    "conflicts": ["sku_mismatch"],
    "reason": "Same family but SKU differs, so keep for manual review.",
    "recommended_human_action": "needs_research",
}


def product(shop, title, sku=None, brand="Lenovo", top_category="Informatique", price=1000):
    return {
        "shop": shop,
        "url": f"https://example.test/{shop}/{normalize_sku(sku or title)}",
        "title": title,
        "sku": sku,
        "brand": brand,
        "top_category": top_category,
        "low_category": "Ordinateur Portable",
        "subcategory": "Pc Portable",
        "price": price,
        "specifications": {},
        "overview": None,
    }


def review_item(conflicts=None):
    return {
        "left_id": "mytek:0",
        "right_id": "spacenet:0",
        "left_shop": "mytek",
        "right_shop": "spacenet",
        "decision": "review",
        "confidence": 0.86,
        "method": "rules",
        "evidence": {"category_compatible": True},
        "conflicts": conflicts or ["sku_mismatch"],
        "left_product": product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1"),
        "right_product": product("spacenet", "Lenovo IdeaPad 1 8Go 256Go", "SKU-2"),
    }


class FakeTransport:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def create_judgement(self, *, deployment, effort, system_prompt, user_payload, schema):
        self.calls.append((deployment, effort))
        response = self.responses[(deployment, effort)]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, tuple):
            return response
        return response, 10


class FakeReviewAssist:
    def __init__(self, relationship_type="needs_review", confidence=0.82):
        self.relationship_type = relationship_type
        self.confidence = confidence
        self.max_items_seen = None

    def enrich_reviews(self, reviews, max_items=None, selected_deployment=None):
        self.max_items_seen = max_items
        enriched = []
        for item in reviews[: max_items or len(reviews)]:
            enriched.append(
                {
                    **item,
                    "ai_decision": relationship_to_decision(self.relationship_type),
                    "ai_relationship_type": self.relationship_type,
                    "ai_confidence": self.confidence,
                    "matched_attributes": ["brand", "model"],
                    "conflicts": item.get("conflicts", []),
                    "reason": "Fake review assist keeps this for manual review.",
                    "recommended_human_action": recommended_action(self.relationship_type),
                    "model_used": "fast-model",
                    "reasoning_effort_used": "high",
                    "latency_ms": 5,
                }
            )
        return enriched, {
            "ai_selected_model": "fast-model",
            "ai_reasoning_effort": "high",
            "ai_calls": len(enriched),
            "ai_failures": 0,
            "ai_latency_p50_ms": 5,
            "ai_latency_p95_ms": 5,
            "ai_schema_valid_rate": 1.0,
        }


def relationship_to_decision(relationship_type):
    if relationship_type == "exact_match":
        return "match"
    if relationship_type == "reject":
        return "reject"
    return "review"


def recommended_action(relationship_type):
    if relationship_type == "exact_match":
        return "accept_exact"
    if relationship_type == "same_family":
        return "same_family"
    if relationship_type == "reject":
        return "reject"
    return "needs_research"


class AzureAIConfigTests(unittest.TestCase):
    def test_env_resolution_prefers_aipilot_endpoint_and_hides_secret(self):
        config = load_azure_ai_config(
            {
                "AZURE_OPENAI_API_KEY": "secret-value",
                "AIPILOT_OPENAI_BASE_URL": "https://preferred.example.openai.azure.com",
                "AZURE_OPENAI_ENDPOINT": "https://secondary.example.openai.azure.com",
                "AZURE_RESOURCE_NAME": "fallback-resource",
            }
        )

        self.assertEqual(config.api_key, "secret-value")
        self.assertEqual(config.endpoint, "https://preferred.example.openai.azure.com")
        self.assertNotIn("secret-value", repr(config))

    def test_aipilot_path_endpoint_uses_openai_compatible_base_url_mode(self):
        config = load_azure_ai_config(
            {
                "AZURE_OPENAI_API_KEY": "secret-value",
                "AIPILOT_OPENAI_BASE_URL": "https://nextgen.azure-api.net/api/openai/v1",
            }
        )

        self.assertTrue(config.use_openai_base_url)
        self.assertEqual(config.endpoint, "https://nextgen.azure-api.net/api/openai/v1")
        self.assertEqual(
            config.deployments,
            [
                "gpt-5.5-1",
                "gpt-5.4-1",
                "gpt-oss-120b",
            ],
        )

    def test_aipilot_deployment_env_is_preferred_before_defaults(self):
        config = load_azure_ai_config(
            {
                "AZURE_OPENAI_API_KEY": "secret-value",
                "AIPILOT_OPENAI_BASE_URL": "https://nextgen.azure-api.net/api/openai/v1",
                "AZURE_OPENAI_DEPLOYMENT": "custom-launcher-model",
                "OPENAI_MODEL": "gpt-5.5-1",
            }
        )

        self.assertEqual(config.deployments[0], "custom-launcher-model")
        self.assertEqual(config.deployments[1], "gpt-5.5-1")
        self.assertEqual(len(config.deployments), len(set(config.deployments)))

    def test_deployment_registry_includes_user_models_and_env_override(self):
        self.assertEqual(
            DEFAULT_AZURE_DEPLOYMENTS,
            [
                "GPT-5.3 Codex",
                "GPT-5.4 Pro",
                "GPT-5.4 secondary",
                "GPT-5.4-1",
                "GPT-OSS 120B",
                "AIPilot Kimi K2.6",
            ],
        )
        config = load_azure_ai_config(
            {
                "AZURE_OPENAI_API_KEY": "key",
                "AIPILOT_OPENAI_BASE_URL": "https://endpoint.example",
                "AZURE_OPENAI_DEPLOYMENTS_JSON": json.dumps(["fast", "safe"]),
            }
        )

        self.assertEqual(config.deployments, ["fast", "safe"])


class AzureReviewAssistTests(unittest.TestCase):
    def test_xhigh_is_attempted_before_high_fallback(self):
        transport = FakeTransport(
            {
                ("fast", "xhigh"): UnsupportedReasoningEffort("xhigh unsupported"),
                ("fast", "high"): (VALID_JUDGEMENT, 12),
            }
        )
        assist = AzureReviewAssist(
            config=load_azure_ai_config(
                {
                    "AZURE_OPENAI_API_KEY": "key",
                    "AIPILOT_OPENAI_BASE_URL": "https://endpoint.example",
                    "AZURE_OPENAI_DEPLOYMENTS_JSON": json.dumps(["fast"]),
                }
            ),
            transport=transport,
        )

        enriched = assist.judge_review_item(review_item(), "fast")

        self.assertEqual(transport.calls, [("fast", "xhigh"), ("fast", "high")])
        self.assertEqual(enriched["reasoning_effort_used"], "high")
        self.assertEqual(enriched["model_used"], "fast")

    def test_model_rejecting_xhigh_and_high_is_excluded(self):
        transport = FakeTransport(
            {
                ("bad", "xhigh"): UnsupportedReasoningEffort("xhigh unsupported"),
                ("bad", "high"): UnsupportedReasoningEffort("high unsupported"),
            }
        )
        assist = AzureReviewAssist(
            config=load_azure_ai_config(
                {
                    "AZURE_OPENAI_API_KEY": "key",
                    "AIPILOT_OPENAI_BASE_URL": "https://endpoint.example",
                    "AZURE_OPENAI_DEPLOYMENTS_JSON": json.dumps(["bad"]),
                }
            ),
            transport=transport,
        )

        result = benchmark_models([review_item()], assist, deployments=["bad"])

        self.assertIsNone(result["selected_model"])
        self.assertFalse(result["models"][0]["eligible"])
        self.assertEqual(result["models"][0]["schema_valid_rate"], 0.0)

    def test_schema_validation_rejects_invalid_judgement(self):
        valid, errors = validate_pair_judgement(VALID_JUDGEMENT)
        self.assertTrue(valid, errors)

        invalid, errors = validate_pair_judgement({"relationship_type": "exact_match", "confidence": 1.2})

        self.assertFalse(invalid)
        self.assertIn("matched_attributes", " ".join(errors))

    def test_benchmark_selects_fastest_passing_not_fastest_raw(self):
        aggressive = {
            **VALID_JUDGEMENT,
            "relationship_type": "exact_match",
            "confidence": 0.99,
            "conflicts": [],
            "reason": "Incorrectly matches despite a model conflict.",
            "recommended_human_action": "accept_exact",
        }
        transport = FakeTransport(
            {
                ("too_fast", "xhigh"): (aggressive, 5),
                ("fast_pass", "xhigh"): (VALID_JUDGEMENT, 20),
                ("slow_pass", "xhigh"): (VALID_JUDGEMENT, 100),
            }
        )
        assist = AzureReviewAssist(
            config=load_azure_ai_config(
                {
                    "AZURE_OPENAI_API_KEY": "key",
                    "AIPILOT_OPENAI_BASE_URL": "https://endpoint.example",
                }
            ),
            transport=transport,
        )

        result = benchmark_models(
            [review_item(conflicts=["model_conflict"])],
            assist,
            deployments=["too_fast", "fast_pass", "slow_pass"],
        )

        self.assertEqual(result["selected_model"], "fast_pass")
        self.assertEqual(result["selected_reasoning_effort"], "xhigh")
        self.assertFalse(result["models"][0]["eligible"])

    def test_same_sku_evidence_allows_noisy_model_conflict_in_policy_gate(self):
        item = review_item(conflicts=["model_conflict", "tier_conflict"])
        item["evidence"] = {
            "left_sku": "82LX00CFFG",
            "right_sku": "82LX00CFFG",
            "left_brand": "lenovo",
            "right_brand": "lenovo",
            "category_compatible": True,
        }
        enriched = {
            "ai_relationship_type": "exact_match",
            "ai_confidence": 0.95,
        }

        self.assertTrue(has_strong_same_sku_evidence(item))
        self.assertFalse(violates_review_policy(item, enriched))

    def test_same_sku_evidence_allows_noisy_conflicts_for_ai_promotion(self):
        item = review_item(conflicts=["model_conflict", "tier_conflict", "color_conflict"])
        item.update(
            {
                "ai_relationship_type": "exact_match",
                "ai_confidence": 0.95,
                "evidence": {
                    "left_sku": "82LX00CFFG",
                    "right_sku": "82LX00CFFG",
                    "left_brand": "lenovo",
                    "right_brand": "lenovo",
                    "category_compatible": True,
                },
            }
        )

        self.assertTrue(can_promote_ai_match(item))

    def test_ai_promoted_edge_keeps_resolved_rule_conflicts_out_of_cluster_conflicts(self):
        item = review_item(conflicts=["model_conflict"])
        item.update(
            {
                "ai_relationship_type": "exact_match",
                "ai_decision": "match",
                "ai_confidence": 0.96,
                "matched_attributes": ["same normalized sku"],
                "ai_conflicts": ["ai noted harmless wording difference"],
                "reason": "The deterministic model conflict is a tokenization false positive.",
                "model_used": "gpt-5.5-1",
                "reasoning_effort_used": "xhigh",
            }
        )

        edge = ai_promoted_edge(item)

        self.assertEqual(edge["conflicts"], [])
        self.assertEqual(edge["evidence"]["rule_conflicts_resolved_by_ai"], ["model_conflict"])
        self.assertEqual(edge["evidence"]["ai_reported_conflicts"], ["ai noted harmless wording difference"])

    def test_cached_ai_review_items_are_normalized_with_split_conflicts(self):
        item = review_item(conflicts=["model_conflict"])
        cached = {
            **item,
            "ai_relationship_type": "exact_match",
            "ai_confidence": 0.96,
            "conflicts": ["model_conflict", "ai noted title wording"],
        }

        normalized = normalize_cached_review_item(item, cached)

        self.assertEqual(normalized["rule_conflicts"], ["model_conflict"])
        self.assertEqual(normalized["ai_conflicts"], ["ai noted title wording"])
        self.assertEqual(normalized["conflicts"], ["ai noted title wording", "model_conflict"])


class ReviewAssistIntegrationTests(unittest.TestCase):
    def test_review_assist_writes_ai_queue_without_changing_clusters(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            (root / "top_category_matches.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "canonical": "Informatique",
                                "mytek": ["Informatique"],
                                "spacenet": ["Informatique"],
                                "tunisianet": ["Informatique"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1"),
                    ]
                ),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product("spacenet", "Lenovo IdeaPad 1 8Go 256Go", "SKU-1"),
                        product("spacenet", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-2"),
                    ]
                ),
                encoding="utf-8",
            )
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")

            run_matcher(root)
            deterministic_clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))

            summary = run_matcher(
                root,
                use_ai=True,
                ai_mode="review-assist",
                ai_reviewer=FakeReviewAssist(),
                max_ai_pairs=5,
            )
            ai_clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))
            ai_reviews = json.loads((root / "manual_review_queue_ai.json").read_text(encoding="utf-8"))

            self.assertEqual(ai_clusters, deterministic_clusters)
            self.assertTrue(ai_reviews)
            self.assertEqual(summary["ai_selected_model"], "fast-model")
            self.assertTrue((root / "model_benchmark_results.json").exists())

    def test_ai_adjudication_can_promote_clean_high_confidence_review_pair(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            (root / "top_category_matches.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "canonical": "Informatique",
                                "mytek": ["Informatique"],
                                "spacenet": ["Informatique"],
                                "tunisianet": ["Informatique"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps([product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1")]),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text(
                json.dumps([product("spacenet", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-2")]),
                encoding="utf-8",
            )
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")

            summary = run_matcher(
                root,
                use_ai=True,
                ai_mode="adjudicate",
                ai_reviewer=FakeReviewAssist(relationship_type="exact_match", confidence=0.96),
                max_ai_pairs=5,
            )
            clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))

            self.assertEqual(len(clusters), 1)
            self.assertEqual(clusters[0]["match_method"], "embedding_ai")
            self.assertEqual(summary["ai_promoted_edges"], 1)

    def test_max_ai_pairs_all_processes_the_full_review_queue(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            (root / "top_category_matches.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "canonical": "Informatique",
                                "mytek": ["Informatique"],
                                "spacenet": ["Informatique"],
                                "tunisianet": ["Informatique"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product("mytek", f"PC Portable Lenovo IdeaPad {index} 8Go 256Go", f"M-{index}")
                        for index in range(3)
                    ]
                ),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text(
                json.dumps(
                    [
                        product("spacenet", f"PC Portable Lenovo IdeaPad {index} 8Go 256Go", f"S-{index}")
                        for index in range(3)
                    ]
                ),
                encoding="utf-8",
            )
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")
            reviewer = FakeReviewAssist()

            summary = run_matcher(root, use_ai=True, ai_reviewer=reviewer, max_ai_pairs="all")

            self.assertIsNone(reviewer.max_items_seen)
            self.assertEqual(summary["ai_calls"], summary["review_edges"])

    def test_ai_same_family_updates_families_without_exact_cluster(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shop in ["mytek", "spacenet", "tunisianet"]:
                (root / shop).mkdir()
            (root / "top_category_matches.json").write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "canonical": "Informatique",
                                "mytek": ["Informatique"],
                                "spacenet": ["Informatique"],
                                "tunisianet": ["Informatique"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "mytek" / "products_detailed.json").write_text(
                json.dumps([product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go Noir", "SKU-1")]),
                encoding="utf-8",
            )
            (root / "spacenet" / "products_detailed.json").write_text(
                json.dumps([product("spacenet", "PC Portable Lenovo IdeaPad 1 8Go 256Go Bleu", "SKU-2")]),
                encoding="utf-8",
            )
            (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")

            summary = run_matcher(
                root,
                use_ai=True,
                ai_mode="adjudicate",
                ai_reviewer=FakeReviewAssist(relationship_type="same_family", confidence=0.94),
                max_ai_pairs="all",
            )
            clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))
            families = json.loads((root / "product_families.json").read_text(encoding="utf-8"))

            self.assertEqual(clusters, [])
            self.assertEqual(len(families), 1)
            self.assertEqual(summary["ai_family_edges"], 1)

    def test_ai_promotion_rejects_hard_conflicts(self):
        from product_matcher.runner import can_promote_ai_match

        self.assertFalse(
            can_promote_ai_match(
                {
                    "ai_relationship_type": "exact_match",
                    "ai_confidence": 0.99,
                    "conflicts": ["model_conflict"],
                },
                auto_threshold=0.92,
            )
        )


if __name__ == "__main__":
    unittest.main()
