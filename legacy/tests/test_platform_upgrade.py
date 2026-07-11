import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from product_matcher.normalization import extract_attributes, normalize_sku
from product_matcher.runner import run_matcher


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


def write_fixture(root, left=None, right=None):
    root = Path(root)
    for shop in ["mytek", "spacenet", "tunisianet"]:
        (root / shop).mkdir(exist_ok=True)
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
        json.dumps([left or product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1")]),
        encoding="utf-8",
    )
    (root / "spacenet" / "products_detailed.json").write_text(
        json.dumps([right or product("spacenet", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-2")]),
        encoding="utf-8",
    )
    (root / "tunisianet" / "products_detailed.json").write_text("[]", encoding="utf-8")


class SQLiteLabelTests(unittest.TestCase):
    def test_state_creates_tables_and_exports_labels(self):
        from product_matcher.state import MatcherState

        with TemporaryDirectory() as tmp:
            state = MatcherState(Path(tmp) / "matcher_state.sqlite")
            state.init()
            key = state.save_label(
                product("mytek", "Lenovo A", "A"),
                product("spacenet", "Lenovo A", "B"),
                decision="accept_exact",
                reason="same product",
                reviewer="tester",
            )
            state.export_labels(Path(tmp))

            labels = state.load_labels()

            self.assertIn(key, labels)
            self.assertTrue((Path(tmp) / "manual_labels.jsonl").exists())
            self.assertTrue((Path(tmp) / "manual_labels.csv").exists())

    def test_labels_override_future_matching_runs(self):
        from product_matcher.state import MatcherState

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root)
            run_matcher(root)
            first_clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))
            self.assertEqual(first_clusters, [])

            state = MatcherState(root / "matcher_state.sqlite")
            state.init()
            state.save_label(
                product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1"),
                product("spacenet", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-2"),
                decision="accept_exact",
                reason="human verified",
            )

            run_matcher(root)
            second_clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))

            self.assertEqual(len(second_clusters), 1)
            self.assertEqual(second_clusters[0]["match_method"], "manual")

    def test_same_family_label_creates_family_not_exact_cluster(self):
        from product_matcher.state import MatcherState

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = product("mytek", "Smartphone Samsung Galaxy S26 5G 12Go 256Go Noir", "S26-BLK", "Samsung")
            right = product("spacenet", "Smartphone Samsung Galaxy S26 5G 12Go 256Go Bleu", "S26-BLU", "Samsung")
            write_fixture(root, left, right)
            state = MatcherState(root / "matcher_state.sqlite")
            state.init()
            state.save_label(left, right, decision="same_family", reason="color variant")

            run_matcher(root)
            clusters = json.loads((root / "product_clusters.json").read_text(encoding="utf-8"))
            families = json.loads((root / "product_families.json").read_text(encoding="utf-8"))

            self.assertEqual(clusters, [])
            self.assertEqual(len(families), 1)
            self.assertEqual(families[0]["relationship_type"], "same_family")


class EmbeddingCacheTests(unittest.TestCase):
    def test_missing_sentence_transformers_fails_clearly(self):
        from product_matcher.embeddings import LocalSentenceTransformerEmbedder

        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("missing test dependency")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaisesRegex(RuntimeError, "sentence-transformers"):
                LocalSentenceTransformerEmbedder("intfloat/multilingual-e5-small").encode(["passage: Lenovo"])

    def test_real_embedding_cache_writes_npz_and_generates_candidates(self):
        from product_matcher.embeddings import EmbeddingCache

        class FakeSentenceEmbedder:
            backend = "sentence-transformers"

            def __init__(self):
                self.calls = 0

            def encode(self, texts, batch_size=64):
                self.calls += len(texts)
                vectors = []
                for text in texts:
                    is_lenovo = "lenovo" in text.lower()
                    vectors.append([1.0, 0.0] if is_lenovo else [0.0, 1.0])
                return vectors

        with TemporaryDirectory() as tmp:
            embedder = FakeSentenceEmbedder()
            cache = EmbeddingCache(Path(tmp) / "embeddings", "fake-real-model", embedder=embedder)
            products = {
                "mytek:0": product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1"),
                "spacenet:0": product("spacenet", "Lenovo IdeaPad 1 Portable 256Go 8Go", "SKU-2"),
                "tunisianet:0": product("tunisianet", "Imprimante Laser HP", "PRN-1", "HP", "Impression"),
            }

            pairs, result = cache.candidate_pairs(products, min_similarity=0.8)

            self.assertIn(("mytek:0", "spacenet:0"), pairs)
            self.assertEqual(result.backend, "sentence-transformers")
            self.assertEqual(result.vector_count, 3)
            self.assertTrue((Path(tmp) / "embeddings" / "vectors.npz").exists())
            self.assertTrue((Path(tmp) / "embeddings" / "metadata.json").exists())

    def test_embedding_cache_reuses_unchanged_products(self):
        from product_matcher.embeddings import EmbeddingCache

        class FakeEmbedder:
            backend = "sentence-transformers"

            def __init__(self):
                self.calls = 0

            def encode(self, texts, batch_size=64):
                self.calls += len(texts)
                return [[float(len(text)), 1.0] for text in texts]

        with TemporaryDirectory() as tmp:
            embedder = FakeEmbedder()
            cache = EmbeddingCache(Path(tmp) / "embeddings", "fake-model", embedder=embedder)
            products = {"mytek:0": product("mytek", "Lenovo A", "A")}

            first = cache.get_or_build(products)
            second = cache.get_or_build(products)

            self.assertEqual(first.rebuilt_count, 1)
            self.assertEqual(second.reused_count, 1)
            self.assertEqual(embedder.calls, 1)

    def test_embedding_cache_separates_same_sku_different_urls(self):
        from product_matcher.embeddings import EmbeddingCache

        class FakeEmbedder:
            backend = "sentence-transformers"

            def __init__(self):
                self.calls = 0

            def encode(self, texts, batch_size=64):
                self.calls += len(texts)
                return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]

        with TemporaryDirectory() as tmp:
            embedder = FakeEmbedder()
            cache = EmbeddingCache(Path(tmp) / "embeddings", "fake-model", embedder=embedder)
            products = {
                "mytek:0": {
                    **product("mytek", "Lenovo IdeaPad 8Go", "SAME-SKU"),
                    "url": "https://example.test/mytek/a",
                },
                "mytek:1": {
                    **product("mytek", "Lenovo IdeaPad 16Go", "SAME-SKU"),
                    "url": "https://example.test/mytek/b",
                },
            }

            first = cache.get_or_build(products)
            second = cache.get_or_build(products)

            self.assertEqual(first.rebuilt_count, 2)
            self.assertEqual(second.rebuilt_count, 0)
            self.assertEqual(second.reused_count, 2)
            self.assertEqual(embedder.calls, 2)

    def test_run_matcher_passes_embedding_options_to_cache(self):
        class FakeCache:
            calls = []

            def __init__(self, cache_dir, model_name, device="auto", batch_size=64):
                self.cache_dir = cache_dir
                self.model_name = model_name
                self.device = device
                self.batch_size = batch_size

            def candidate_pairs(self, products_by_id, top_k=3, min_similarity=0.78, rebuild=False):
                FakeCache.calls.append(
                    {
                        "device": self.device,
                        "batch_size": self.batch_size,
                        "top_k": top_k,
                        "min_similarity": min_similarity,
                        "product_count": len(products_by_id),
                    }
                )
                from product_matcher.embeddings import EmbeddingBuildResult

                return {("mytek:0", "spacenet:0")}, EmbeddingBuildResult(
                    vectors_by_id={},
                    rebuilt_count=2,
                    reused_count=0,
                    model_name=self.model_name,
                    backend="sentence-transformers",
                    vector_count=2,
                    duration_ms=12,
                )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = product("mytek", "PC Portable Lenovo IdeaPad 1 8Go 256Go", "SKU-1")
            right = product("spacenet", "Lenovo IdeaPad 1 Portable 256Go 8Go", "SKU-2")
            write_fixture(root, left, right)

            with patch("product_matcher.runner.EmbeddingCache", FakeCache):
                summary = run_matcher(
                    root,
                    use_embeddings=True,
                    embedding_device="cpu",
                    embedding_batch_size=16,
                    embedding_top_k=7,
                    embedding_min_similarity=0.67,
                    max_candidate_pairs=100,
                )

            self.assertTrue(summary["embedding_enabled"])
            self.assertEqual(summary["embedding_backend"], "sentence-transformers")
            self.assertGreaterEqual(summary["embedding_candidate_pairs"], 1)
            self.assertEqual(FakeCache.calls[0]["device"], "cpu")
            self.assertEqual(FakeCache.calls[0]["batch_size"], 16)
            self.assertEqual(FakeCache.calls[0]["top_k"], 7)
            self.assertEqual(FakeCache.calls[0]["min_similarity"], 0.67)


class AICacheTests(unittest.TestCase):
    def test_ai_review_cache_avoids_second_transport_call(self):
        from product_matcher.ai import AzureReviewAssist
        from product_matcher.state import MatcherState
        from tests.test_ai_review import FakeTransport, VALID_JUDGEMENT, review_item

        with TemporaryDirectory() as tmp:
            state = MatcherState(Path(tmp) / "matcher_state.sqlite")
            state.init()
            transport = FakeTransport({("fast", "xhigh"): (VALID_JUDGEMENT, 10)})
            assist = AzureReviewAssist(transport=transport, state=state)

            first = assist.judge_review_item(review_item(), "fast")
            second = assist.judge_review_item(review_item(), "fast")

            self.assertEqual(first["ai_decision"], second["ai_decision"])
            self.assertEqual(len(transport.calls), 1)

    def test_ai_summary_separates_live_calls_from_cache_hits(self):
        from product_matcher.ai import AzureReviewAssist
        from product_matcher.state import MatcherState
        from tests.test_ai_review import FakeTransport, VALID_JUDGEMENT, review_item

        with TemporaryDirectory() as tmp:
            state = MatcherState(Path(tmp) / "matcher_state.sqlite")
            state.init()
            transport = FakeTransport({("fast", "xhigh"): (VALID_JUDGEMENT, 10)})
            assist = AzureReviewAssist(transport=transport, state=state, concurrency=1)

            enriched, summary = assist.enrich_reviews(
                [review_item(), review_item()],
                selected_deployment="fast",
            )

            self.assertEqual(len(enriched), 2)
            self.assertEqual(len(transport.calls), 1)
            self.assertEqual(summary["ai_calls"], 1)
            self.assertEqual(summary["ai_cache_hits"], 1)
            self.assertEqual(summary["ai_cache_hit_rate"], 0.5)

    def test_ai_cache_separates_same_sku_different_urls(self):
        from product_matcher.ai import AzureReviewAssist
        from product_matcher.state import MatcherState
        from tests.test_ai_review import FakeTransport, VALID_JUDGEMENT, review_item

        with TemporaryDirectory() as tmp:
            state = MatcherState(Path(tmp) / "matcher_state.sqlite")
            state.init()
            transport = FakeTransport({("fast", "xhigh"): (VALID_JUDGEMENT, 10)})
            assist = AzureReviewAssist(transport=transport, state=state, concurrency=1)
            first_item = review_item()
            second_item = review_item()
            second_item["left_product"] = {
                **second_item["left_product"],
                "url": "https://example.test/mytek/same-sku-other-product",
            }
            second_item["right_product"] = {
                **second_item["right_product"],
                "url": "https://example.test/spacenet/same-sku-other-product",
            }

            enriched, summary = assist.enrich_reviews(
                [first_item, second_item],
                selected_deployment="fast",
            )

            self.assertEqual(len(enriched), 2)
            self.assertEqual(len(transport.calls), 2)
            self.assertEqual(summary["ai_calls"], 2)
            self.assertEqual(summary["ai_cache_hits"], 0)


class ReviewAppTests(unittest.TestCase):
    def test_review_app_lists_cards_and_persists_label(self):
        from product_matcher.review_app import ReviewApplication
        from product_matcher.state import MatcherState

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root)
            run_matcher(root)
            app = ReviewApplication(root, MatcherState(root / "matcher_state.sqlite"))

            html = app.render_index()
            items = app.list_reviews({})
            response = app.save_label(
                {
                    "left_product": items[0]["left_product"],
                    "right_product": items[0]["right_product"],
                    "decision": "reject",
                    "reason": "different SKU",
                    "reviewer": "tester",
                }
            )

            self.assertIn("product-card", html)
            self.assertIn("filter-sidebar", html)
            self.assertIn("detail-drawer", html)
            self.assertIn("AI recommendation", html)
            self.assertIn("Reviewer", html)
            self.assertIn("Reason", html)
            self.assertIn("overview-text", html)
            self.assertNotIn("<pre", html)
            self.assertNotIn("JSON exports", html)
            self.assertTrue(items)
            self.assertEqual(response["status"], "ok")

    def test_review_app_filters_shop_pair_category_confidence_and_ai_decision(self):
        from product_matcher.review_app import matches_filters

        item = {
            "left_shop": "mytek",
            "right_shop": "spacenet",
            "confidence": 0.84,
            "ai_decision": "review",
            "conflicts": ["sku_mismatch"],
            "human_label": None,
            "left_product": {"brand": "Lenovo", "top_category": "Informatique"},
            "right_product": {"brand": "Lenovo", "top_category": "Informatique"},
        }

        self.assertTrue(matches_filters(item, {"shop_pair": "mytek:spacenet"}))
        self.assertTrue(matches_filters(item, {"category": "informatique"}))
        self.assertTrue(matches_filters(item, {"min_confidence": "0.8"}))
        self.assertTrue(matches_filters(item, {"ai_decision": "review"}))
        self.assertFalse(matches_filters(item, {"min_confidence": "0.9"}))

    def test_review_app_hides_ai_promoted_pairs_by_default(self):
        from product_matcher.review_app import ReviewApplication
        from product_matcher.state import MatcherState
        from tests.test_ai_review import review_item

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            promoted = {
                **review_item(),
                "ai_applied_to_cluster": True,
                "ai_relationship_type": "exact_match",
                "ai_decision": "match",
            }
            unresolved = {
                **review_item(),
                "left_id": "mytek:1",
                "right_id": "spacenet:1",
                "ai_applied_to_family": True,
                "ai_relationship_type": "same_family",
                "ai_decision": "review",
            }
            (root / "manual_review_queue_ai.json").write_text(
                json.dumps([promoted, unresolved]),
                encoding="utf-8",
            )
            app = ReviewApplication(root, MatcherState(root / "matcher_state.sqlite"))

            default_items = app.list_reviews({})
            audit_items = app.list_reviews({"include_resolved": "1"})

            self.assertEqual(len(default_items), 1)
            self.assertEqual(default_items[0]["left_id"], "mytek:1")
            self.assertEqual(len(audit_items), 2)


class DashboardAndExtractionTests(unittest.TestCase):
    def test_dashboard_is_generated_after_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root)
            run_matcher(root)
            dashboard = (root / "run_quality_dashboard.html").read_text(encoding="utf-8")

            self.assertIn("Run Quality Dashboard", dashboard)
            self.assertIn("Review Queue", dashboard)

    def test_dashboard_renders_benchmark_as_table(self):
        from product_matcher.dashboard import render_dashboard

        html = render_dashboard(
            {"ai_selected_model": "gpt-5.5-1", "ai_reasoning_effort": "xhigh"},
            Counter(),
            [],
            [],
            {
                "selected_model": "gpt-5.5-1",
                "models": [
                    {
                        "deployment": "gpt-5.5-1",
                        "eligible": True,
                        "reasoning_effort": "xhigh",
                        "schema_valid_rate": 1.0,
                        "policy_violations": 0,
                        "failures": 0,
                        "latency_p50_ms": 10,
                        "latency_p95_ms": 20,
                    }
                ],
            },
        )

        self.assertIn("<th>Deployment</th>", html)
        self.assertIn("gpt-5.5-1", html)
        self.assertNotIn("{&#x27;selected_model&#x27;", html)

    def test_better_spec_extraction_returns_debug_fields(self):
        attrs = extract_attributes(
            "Ecran Gaming ASUS 27 pouces 2560x1440 180Hz HDMI DisplayPort",
            {"EAN": "4711081234567"},
        )

        self.assertEqual(attrs["screen_size"], 27.0)
        self.assertEqual(attrs["refresh_rate_hz"], 180)
        self.assertEqual(attrs["resolution"], "2560x1440")
        self.assertIn("4711081234567", attrs["ean_codes"])
        self.assertGreater(attrs["extraction_confidence"], 0)
        self.assertTrue(attrs["raw_attribute_matches"])


class PackagingTests(unittest.TestCase):
    def test_packaging_files_exist(self):
        root = Path(__file__).resolve().parents[1]

        self.assertTrue((root / "pyproject.toml").exists())
        self.assertTrue((root / "README.md").exists())
        self.assertTrue((root / ".gitignore").exists())

    def test_real_pipeline_scripts_exist_and_support_dry_run(self):
        root = Path(__file__).resolve().parents[1]
        scripts = [
            root / "scripts" / "setup_real_pipeline.ps1",
            root / "scripts" / "run_full_pipeline.ps1",
            root / "scripts" / "open_review_app.ps1",
            root / "scripts" / "export_labels.ps1",
        ]

        for script in scripts:
            text = script.read_text(encoding="utf-8")
            self.assertIn("DryRun", text)
            self.assertIn("param", text)

    def test_requirements_include_complete_pipeline_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        requirements = (root / "requirements.txt").read_text(encoding="utf-8")
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")

        for dependency in ["openai", "sentence-transformers", "numpy", "scikit-learn"]:
            self.assertIn(dependency, requirements)
            self.assertIn(dependency, pyproject)


if __name__ == "__main__":
    unittest.main()
