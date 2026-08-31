"""Tests for the paginated review API, cluster split, and parquet artifact round-trips."""

import pytest
from fastapi.testclient import TestClient

from matcher import artifacts
from matcher.config import Config
from matcher.state.db import StateDB
from tests.conftest import make_product


def queue_item(i, reason="ai_uncertain", confidence=0.6, left_shop="shop_a", right_shop="shop_b"):
    return {
        "pair_id": f"l{i}||r{i}",
        "left": {"id": f"l{i}", "shop": left_shop, "title": f"Product {i}", "attrs": {}},
        "right": {"id": f"r{i}", "shop": right_shop, "title": f"Product {i}", "attrs": {}},
        "rule_confidence": confidence,
        "rule_conflicts": [],
        "matched_attributes": [],
        "sources": ["emb"],
        "emb_sim": 0.8,
        "review_reason": reason,
        "ai_judgement": None,
    }


@pytest.fixture
def review_db(tmp_path):
    db = StateDB(tmp_path / "state.sqlite")
    items = [queue_item(i) for i in range(40)]
    items += [queue_item(100 + i, reason="ai_failed", confidence=0.3, right_shop="shop_c") for i in range(10)]
    db.replace_review_queue("run1", items)
    yield db
    db.close()


class TestReviewQueueDB:
    def test_pagination(self, review_db):
        page1, total = review_db.query_review_queue(offset=0, limit=20)
        page2, _ = review_db.query_review_queue(offset=20, limit=20)
        assert total == 50
        assert len(page1) == 20 and len(page2) == 20
        assert {i["pair_id"] for i in page1}.isdisjoint({i["pair_id"] for i in page2})

    def test_filter_by_reason_and_shop(self, review_db):
        items, total = review_db.query_review_queue(reason="ai_failed")
        assert total == 10 and all(i["review_reason"] == "ai_failed" for i in items)
        _, total_c = review_db.query_review_queue(shop="shop_c")
        assert total_c == 10

    def test_confidence_band(self, review_db):
        _, mid = review_db.query_review_queue(band="mid")
        _, low = review_db.query_review_queue(band="low")
        assert mid == 40 and low == 10

    def test_labeled_filter_and_stats(self, review_db):
        review_db.save_label("l0||r0", "l0", "r0", "exact_match", "", "tester")
        labeled, n_labeled = review_db.query_review_queue(labeled=True)
        assert n_labeled == 1 and labeled[0]["label"]["decision"] == "exact_match"
        _, n_unlabeled = review_db.query_review_queue(labeled=False)
        assert n_unlabeled == 49
        stats = review_db.review_queue_stats()
        assert stats["total"] == 50 and stats["labeled"] == 1
        assert any(r["reason"] == "ai_failed" and r["n"] == 10 for r in stats["reasons"])


class TestReviewServer:
    @pytest.fixture
    def client(self, tmp_path, review_db, monkeypatch):
        from matcher.review.server import create_app

        cfg = Config()
        cfg.data.state_db = str(tmp_path / "state.sqlite")
        cfg.data.output_root = str(tmp_path / "output")
        latest = tmp_path / "output" / "latest"
        latest.mkdir(parents=True)
        from matcher.util import write_json

        write_json(
            latest / "matched_products.json",
            [
                {
                    "cluster_id": "c1",
                    "canonical_title": "HP Victus 15",
                    "canonical_brand": "hp",
                    "size": 3,
                    "min_confidence": 0.9,
                    "members": {
                        "shop_a": [
                            {"id": "a1", "title": "HP Victus", "price": 2500, "url": "", "stock_status": ""}
                        ],
                        "shop_b": [
                            {
                                "id": "b1",
                                "title": "HP Victus 15",
                                "price": 2600,
                                "url": "",
                                "stock_status": "",
                            },
                            {
                                "id": "b2",
                                "title": "HP Victus 15 bis",
                                "price": 2650,
                                "url": "",
                                "stock_status": "",
                            },
                        ],
                    },
                }
            ],
        )
        client = TestClient(create_app(cfg))
        # Write endpoints refuse an unnamed browser; naming once here is what a real
        # reviewer does before their first click.
        client.post("/api/me", json={"reviewer": "Tester"})
        return client

    def test_paginated_queue_endpoint(self, client):
        response = client.get("/api/queue?limit=10&offset=0")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 50 and len(data["items"]) == 10

    def test_label_endpoint_rejects_bad_decision(self, client):
        response = client.post(
            "/api/label",
            json={
                "pair_id": "x||y",
                "left_id": "x",
                "right_id": "y",
                "decision": "banana",
            },
        )
        assert response.status_code == 400

    def test_cluster_browser_and_split(self, client):
        listing = client.get("/api/clusters").json()
        assert listing["total"] == 1
        detail = client.get("/api/clusters/c1").json()
        assert detail["size"] == 3
        split = client.post("/api/clusters/c1/split").json()
        # a1-b1 and a1-b2 are cross-shop; b1-b2 same shop is skipped
        assert split["reject_labels_created"] == 2
        assert split["truncated"] is False and split["dissolves"] is True

    def test_a_capped_split_admits_it_will_not_dissolve(self, client, monkeypatch):
        """Rejecting a subset of a clique leaves it merged, so saying otherwise is a lie.

        The cap bites on the largest clusters -- the ones most worth splitting. 12 of the
        18,261 clusters in the last real run exceed it, the biggest at 1,123 edges.
        """
        monkeypatch.setattr("matcher.review.server.MAX_SPLIT_EDGES", 1)
        split = client.post("/api/clusters/c1/split").json()
        assert split["reject_labels_created"] == 1
        assert split["cross_shop_pairs"] == 2
        assert split["truncated"] is True and split["dissolves"] is False
        assert "NOT fully dissolve" in split["note"]

    def test_stats_endpoint(self, client):
        stats = client.get("/api/stats").json()
        assert stats["queue"]["total"] == 50


class TestArtifacts:
    def test_products_roundtrip(self, tmp_path):
        products = [make_product(), make_product(pid="shop_b:u:2", shop="shop_b", price=None)]
        for p in products:
            p["sku_set"] = ["abc123"]
            p["dup_group_size"] = 1
            p["source_row_index"] = 0
        path = tmp_path / "products.parquet"
        artifacts.write_products(path, products)
        loaded = artifacts.read_products(path)
        assert len(loaded) == 2
        assert loaded[0]["id"] == products[0]["id"]
        assert loaded[0]["attrs"] == products[0]["attrs"]
        assert loaded[1]["price"] is None
        assert loaded[0]["sku_set"] == ["abc123"]

    def test_candidates_roundtrip(self, tmp_path):
        pairs = {
            ("a", "b"): {"sources": {"emb", "brand_fp"}, "emb_sim": 0.91, "bm25": None},
            ("a", "c"): {"sources": {"bm25"}, "emb_sim": None, "bm25": 0.7},
        }
        path = tmp_path / "candidates.parquet"
        artifacts.write_candidates(path, pairs, {"emb": 2})
        loaded, stats = artifacts.read_candidates(path)
        assert loaded[("a", "b")]["sources"] == {"emb", "brand_fp"}
        assert loaded[("a", "b")]["emb_sim"] == pytest.approx(0.91, abs=1e-4)
        assert loaded[("a", "c")]["emb_sim"] is None
        assert stats == {"emb": 2}

    def test_pair_scores_and_clusters(self, tmp_path):
        rows = [
            {
                "left_id": "a",
                "right_id": "b",
                "rule_confidence": 0.7,
                "rule_conflicts": ["ram_conflict"],
                "reranker_score": 0.95,
                "classifier_prob": None,
                "ai_relationship": None,
                "ai_confidence": None,
                "ai_model": None,
                "final_route": "reranker_accept",
            }
        ]
        assert artifacts.write_pair_scores(tmp_path / "scores.parquet", rows) == 1
        clusters = [
            {
                "cluster_id": "c1",
                "canonical_title": "T",
                "canonical_brand": "b",
                "size": 2,
                "min_confidence": 0.9,
                "members": {
                    "shop_a": [
                        {"id": "a", "title": "T", "url": "", "price": 10.0, "stock_status": "in_stock"}
                    ],
                    "shop_b": [
                        {"id": "b", "title": "T", "url": "", "price": 12.0, "stock_status": "in_stock"}
                    ],
                },
            }
        ]
        assert artifacts.write_clusters(tmp_path / "clusters.parquet", clusters) == 2


class _NullProgress:
    """Minimal stand-in for rich's Progress: the stage only adds and updates tasks."""

    def add_task(self, *args, **kwargs):
        return 0

    def update(self, *args, **kwargs):
        pass


class TestCandidateCacheInvalidation:
    def test_retrieval_key_changes_with_config(self):
        from matcher.util import sha256_text

        def key(fp, model, top_k):
            return sha256_text(f"{fp}|{model}|{top_k}|0.55|10|v2")

        base = key("fp1", "BAAI/bge-m3", 15)
        assert key("fp1", "BAAI/bge-m3", 15) == base
        assert key("fp2", "BAAI/bge-m3", 15) != base  # data changed
        assert key("fp1", "other-model", 15) != base  # model changed
        assert key("fp1", "BAAI/bge-m3", 30) != base  # knn config changed

    def _run_stage(self, tmp_path, embed_stats):
        import numpy as np
        from conftest import make_product
        from matcher.config import Config
        from matcher.pipeline import _stage_candidates
        from matcher.state.db import StateDB

        cfg = Config()
        cfg.data.cache_dir = str(tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        products = [
            make_product(pid="shop_a:1", shop="shop_a", sku="S1"),
            make_product(pid="shop_b:1", shop="shop_b", sku="S1"),
        ]
        db = StateDB(tmp_path / f"state-{embed_stats.get('model')}.sqlite")
        try:
            _stage_candidates(
                cfg,
                products,
                [p["id"] for p in products],
                [p["shop"] for p in products],
                np.zeros((2, 4), dtype=np.float32),
                _NullProgress(),
                "fp-fixed",
                db,
                fresh=False,
                embed_stats=embed_stats,
            )
            return db._query("SELECT key FROM checkpoints WHERE stage='candidates'")
        finally:
            db.close()

    def test_a_healthy_run_still_checkpoints_under_the_configured_model(self, tmp_path):
        """The key must be unchanged when the encoder used the model that was asked for,
        otherwise this fix would silently discard the cached 8M-pair candidate set."""
        from matcher.config import Config
        from matcher.util import sha256_text

        cfg = Config()
        rows = self._run_stage(tmp_path, {"model": cfg.embedding.model})
        expected = sha256_text(
            f"fp-fixed|{cfg.embedding.model}|{cfg.embedding.knn_top_k}|"
            f"{cfg.embedding.knn_min_similarity}|{cfg.bm25.top_k}|v3"
        )
        assert [r["key"] for r in rows] == [expected]

    def test_a_dead_embedding_arm_is_never_checkpointed(self, tmp_path):
        """kNN supplies most of the cross-shop recall. Caching a pair set built without it
        under a key that looks healthy let one transient GPU failure cap recall forever."""
        assert self._run_stage(tmp_path, {"model": "none"}) == []
