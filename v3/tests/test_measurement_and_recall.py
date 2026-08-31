"""Regression tests for the 2026-08-30 measurement postmortem.

Every test here pins down a failure that shipped silently and was only caught by
manual probing. The common shape is a component reporting success while measuring
nothing: the eval harness scoring an unmeasured layer as clean, the retriever
dropping cross-shop neighbors without saying so, the budget guard counting a
different number than the one it claims to.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from matcher.config import Config
from matcher.state.db import StateDB


# --------------------------------------------------------------- retrieval depth


class TestKnnDepth:
    """A product whose nearest neighbors are all from its own shop used to generate
    ZERO cross-shop candidates: the old code retrieved top_k+5 globally and filtered
    same-shop afterwards. It then showed up as `unmatched`, which reads as "no match
    exists" rather than "never asked"."""

    @staticmethod
    def _corpus(same_shop_dupes):
        """One shop_b product surrounded by `same_shop_dupes` near-identical shop_a
        listings, plus its true cross-shop twin sitting just past them."""
        from matcher.embed.ann import knn_pairs

        rows, ids, shops = [], [], []
        base = np.zeros(8, dtype=np.float32)
        base[0] = 1.0
        for i in range(same_shop_dupes):
            vector = base.copy()
            vector[1] = 0.02 * (i + 1)  # closer to the query than the twin
            rows.append(vector)
            ids.append(f"a{i}")
            shops.append("shop_a")
        twin = base.copy()
        twin[2] = 0.30
        rows.append(twin)
        ids.append("twin")
        shops.append("shop_b")
        rows.append(base.copy())
        ids.append("query")
        shops.append("shop_a")
        matrix = np.array(rows, dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return knn_pairs(ids, shops, matrix, top_k=3, min_similarity=0.5)

    def test_cross_shop_twin_survives_same_shop_crowding(self):
        # 20 same-shop near-duplicates would have consumed the entire old top_k+5=8 budget.
        pairs = self._corpus(same_shop_dupes=20)
        assert ("query", "twin") in pairs or ("twin", "query") in pairs

    def test_no_same_shop_pairs_are_emitted(self):
        pairs = self._corpus(same_shop_dupes=6)
        assert not any(a.startswith("a") and b.startswith("a") for a, b in pairs)

    def test_starvation_is_reported_not_silent(self):
        from matcher.embed.ann import knn_pairs

        self._corpus(same_shop_dupes=6)
        # The counter must exist even when nothing starved, so callers can log a real
        # zero instead of an absent metric that looks the same as "not measured".
        assert isinstance(knn_pairs.last_starved, int)
        assert knn_pairs.last_search_k >= 3

    def test_exact_search_is_used_at_this_corpus_size(self):
        from matcher.embed import ann

        assert ann.EXACT_SEARCH_MAX_PRODUCTS >= 159_505, (
            "the retail corpus must fall on the exact-search side; HNSW misses are "
            "invisible downstream and bound the recall of the whole pipeline"
        )


# --------------------------------------------------------------- ingest filter


class TestNonProductFilter:
    """The ingest filter runs before everything else, so a false positive deletes a
    product outright -- it is never retrieved, never scored, and does not even appear in
    `unmatched`. The 2026-08-30 catalog lost 1,397 real products this way."""

    @staticmethod
    def _reject(title, url=""):
        from matcher.ingest.cleaner import _is_non_product
        from matcher.normalize.text import normalize_free_text

        url = url or "https://shop.tn/produit/" + title.lower().replace(" ", "-")
        identity = normalize_free_text(f"{title} {url}")
        return _is_non_product(url, title, identity, identity, 3)

    @pytest.mark.parametrize(
        "title",
        [
            "Hub SBOX H-404C Type-C 4 Ports USB 3.0",  # "404" inside a model number
            "Presse Grenade Et Agrumes Manuel Beper Md404 Rouge",
            "Imprimante Multifonction CANON MAXIFY GX4040 Couleur Wifi",
            "Jeu HORIZON 2 FORBIDDEN WEST PS5",  # "forbidden" is the game's name
            "Poele Inox 24cm Tefal PRIMARY",  # SKU e3080404 lives in the URL
        ],
    )
    def test_real_products_are_kept(self, title):
        assert self._reject(title) is False

    def test_sku_in_url_does_not_delete_the_product(self):
        assert self._reject("Poele Inox 24cm Tefal PRIMARY",
                            "https://acspace.tn/premery-e3080404-poele-24cm-tout-inox/") is False

    @pytest.mark.parametrize(
        "title",
        ["404", "404 Not Found", "Erreur 404 - Page introuvable", "Access Denied", "HTTP 403"],
    )
    def test_error_pages_are_still_rejected(self, title):
        assert self._reject(title, "https://shop.tn/x") is True

    def test_description_only_matters_when_the_title_is_unusable(self):
        from matcher.ingest.cleaner import _is_non_product
        from matcher.normalize.text import normalize_free_text

        title = "Machine A Laver 8KG LG Vivace F4R3TYG6P 1400T Silver"
        url = "https://acspace.tn/machine-a-laver-8kg-lg-vivace"
        identity = normalize_free_text(f"{title} {url}")
        body = normalize_free_text(f"{title} {url} affichage du code erreur 404 en cas de panne")
        # A real spec sheet mentioning an error code must not delete the product...
        assert _is_non_product(url, title, identity, body, 3) is False
        # ...but with no title, the body is all there is to go on.
        assert _is_non_product(url, "", "", body, 3) is True


# --------------------------------------------------------------- eval harness


class TestBlindLayerDetection:
    def test_layer_with_support_but_no_decisions_is_flagged_unmeasured(self):
        from matcher.evaluation import _metrics

        # Exactly the reranker's situation: 16,000 labelled pairs, none of which it scored.
        # Tuples are (label, prediction); a None prediction is an abstention.
        m = _metrics("reranker", [(1, None), (0, None), (1, None)])
        assert m["support"] == 3 and m["decided"] == 0
        assert m["blind"] is True
        assert "UNMEASURED" in m["note"]
        assert m["coverage"] == 0.0

    def test_a_layer_that_actually_decides_is_not_flagged(self):
        from matcher.evaluation import _metrics

        m = _metrics("reranker", [(1, 1), (0, 0), (1, None)])
        assert "blind" not in m
        assert m["coverage"] == pytest.approx(2 / 3, abs=1e-4)

    def test_silver_set_covers_the_llm_tier_the_gold_set_cannot(self, tmp_path):
        from matcher.score.classifier import FEATURE_NAMES
        from matcher.evaluation import build_golden_set, build_silver_set

        db = StateDB(tmp_path / "state.sqlite")
        try:
            n = len(FEATURE_NAMES)
            rows = [
                # Gold: identifier fast paths, which short-circuit before the reranker
                # and therefore carry no reranker_score at all.
                ("g1", "l1", "r1", [0.0] * n, 1, "barcode"),
                ("g2", "l2", "r2", [0.0] * n, 0, "hard_conflict"),
                # Silver: LLM verdicts, the only rows that carry reranker scores.
                ("s1", "l3", "r3", [0.5] * n, 1, "llm_exact"),
                ("s2", "l4", "r4", [0.5] * n, 0, "llm_reject"),
            ]
            db.add_training_pairs(rows)
            gold = build_golden_set(db)
            silver = build_silver_set(db)
            assert len(gold) == 2, "gold must stay identifier-only"
            assert len(silver) == 2, "silver must pick up the LLM tier"
            assert {r["pair_id"] for r in gold}.isdisjoint({r["pair_id"] for r in silver})
        finally:
            db.close()

    def test_human_labels_win_over_llm_in_the_silver_set(self, tmp_path):
        from matcher.score.classifier import FEATURE_NAMES
        from matcher.evaluation import build_silver_set

        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.add_training_pairs([("s1", "l3", "r3", [0.5] * len(FEATURE_NAMES), 1, "llm_exact")])
            db.save_label("s1", "l3", "r3", "reject", "", "human")
            # A pair a human has ruled on must not be scored against the model's own
            # guess -- that is the circularity this whole module exists to avoid.
            assert [r["pair_id"] for r in build_silver_set(db)] == []
        finally:
            db.close()

    def test_a_human_reject_overrides_the_sku_row_it_contradicts(self, tmp_path):
        """`training_pairs.pair_id` is a primary key, so a bootstrap row and a reviewer's
        verdict on the same pair collide. Adding the training row first and then skipping
        the human label as "already seen" let a bad SKU accept overrule the person
        correcting it -- and it then scored as a true positive for the rules tier."""
        from matcher.score.classifier import FEATURE_NAMES
        from matcher.evaluation import build_golden_set

        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.add_training_pairs([("p1", "l1", "r1", [0.0] * len(FEATURE_NAMES), 1, "sku")])
            db.save_label("p1", "l1", "r1", "reject", "shared SKU, different product", "human")
            gold = {row["pair_id"]: row for row in build_golden_set(db)}
            assert len(gold) == 1, "the pair must appear exactly once, not twice"
            assert gold["p1"]["label"] == 0, "the human decision is the gold label"
            assert gold["p1"]["source"] == "human_override:sku", "the disagreement stays visible"
            assert gold["p1"]["features"] is not None, "stored features are kept for scoring"
        finally:
            db.close()

    def test_rules_fast_paths_are_recorded_even_with_the_classifier_off(self, tmp_path):
        """These rows are the ONLY record that a barcode/SKU accept happened -- the fast
        paths short-circuit before the cascade, so they never reach pair_scores.

        While recording them lived behind `if not cfg.classifier.enabled: return`, and the
        classifier is off by default (it cannot train from bootstrap labels alone), a fresh
        run wrote none. `build_golden_set` was then left with nothing but human labels, of
        which there are currently zero, so every layer scored against an empty gold tier
        and the rules tier -- the highest-trust edges in the graph -- was unauditable.
        """
        from matcher.config import Config
        from matcher.pipeline import _record_bootstrap_pairs
        from tests.test_review_api_and_artifacts import _NullProgress
        from conftest import make_product

        cfg = Config()
        cfg.classifier.enabled = False
        left, right = make_product(pid="a:1", shop="shop_a"), make_product(pid="b:1", shop="shop_b")
        samples = [
            {
                "pair": {
                    "pair_id": "p1",
                    "left_id": "a:1",
                    "right_id": "b:1",
                    "rule_confidence": 0.98,
                    "rule_conflicts": [],
                    "matched_attributes": ["brand"],
                    "sources": ["blocking"],
                    "emb_sim": 0.9,
                    "bm25": 0.8,
                },
                "label": 1,
                "source": "sku",
            }
        ]
        db = StateDB(tmp_path / "state.sqlite")
        try:
            _record_bootstrap_pairs(
                cfg, db, samples, {"a:1": left, "b:1": right}, None, _NullProgress()
            )
            assert db.count_training_pairs() == 1, "recording must not depend on the classifier"
            from matcher.evaluation import build_golden_set

            assert [r["source"] for r in build_golden_set(db)] == ["sku"]
        finally:
            db.close()

    def test_same_family_is_a_gold_negative_not_a_discarded_label(self, tmp_path):
        """A reviewer choosing `same_family` ruled out identity; that is ground truth.

        Dropping it wasted real human effort and left the clusterer and the evaluator
        disagreeing -- family/related are already cannot-link constraints in the graph.
        """
        from matcher.evaluation import build_golden_set

        db = StateDB(tmp_path / "state.sqlite")
        try:
            db.save_label("f1", "l1", "r1", "same_family", "", "human")
            db.save_label("f2", "l2", "r2", "related", "", "human")
            db.save_label("f3", "l3", "r3", "skip", "", "human")
            gold = {row["pair_id"]: row["label"] for row in build_golden_set(db)}
            assert gold == {"f1": 0, "f2": 0}, "skip is an abstention and carries no label"
        finally:
            db.close()


# --------------------------------------------------------------- budget guard


class TestPerRunBudget:
    def test_run_starts_at_zero_spend_despite_ledger_history(self):
        from matcher.ai.tiers import ModelRouter
        from tests.test_tier_router import FakeDB, make_config

        db = FakeDB()
        db.ledger = [("run0", "paid-mid", 0, 0, 3204.79, "")]
        router = ModelRouter(make_config(), db, budget_usd=12_000.0)
        assert router.spent_usd == 0.0
        assert router.lifetime_usd == pytest.approx(3204.79)

    def test_lifetime_and_run_spend_both_advance(self):
        from matcher.ai.tiers import ModelRouter
        from tests.test_tier_router import FakeDB, make_config

        db = FakeDB()
        db.ledger = [("run0", "paid-mid", 0, 0, 100.0, "")]
        router = ModelRouter(make_config(tiers={"paid": ["paid-mid"]}), db, budget_usd=12_000.0)
        router.report_success(router.pick(), 1_000_000, 1_000_000)
        snapshot = router.snapshot()
        assert snapshot["spent_usd"] > 0
        assert snapshot["lifetime_usd"] == pytest.approx(100.0 + snapshot["spent_usd"], abs=1e-4)


# --------------------------------------------------------------- ground truth


def _gt_items():
    return [
        {
            "pair_id": f"gt{i}",
            "left_id": f"l{i}",
            "right_id": f"r{i}",
            "stratum": "llm_accepted" if i < 3 else "reranker_accept",
            "pipeline_matched": 1,
            "pipeline_route": "ai",
            "left": {"id": f"l{i}", "shop": "shop_a", "title": f"P{i}", "attrs": {}},
            "right": {"id": f"r{i}", "shop": "shop_b", "title": f"P{i}", "attrs": {}},
            "rule_confidence": 0.8,
            "reranker_score": 0.99,
            "ai_relationship": "exact_match",
            "ai_confidence": 0.9,
            "rule_conflicts": [],
            "note": "",
        }
        for i in range(6)
    ]


class TestGroundTruthStore:
    @pytest.fixture
    def db(self, tmp_path):
        db = StateDB(tmp_path / "state.sqlite")
        db.replace_ground_truth("gt-1", _gt_items())
        yield db
        db.close()

    def test_query_and_stratum_filter(self, db):
        items, total = db.query_ground_truth(offset=0, limit=10)
        assert total == 6 and len(items) == 6
        _, accepted = db.query_ground_truth(stratum="llm_accepted")
        assert accepted == 3

    def test_labeled_filter_and_agreement(self, db):
        db.save_label("gt0", "l0", "r0", "exact_match", "", "human")  # agrees
        db.save_label("gt1", "l1", "r1", "reject", "", "human")  # disagrees
        _, unlabeled = db.query_ground_truth(labeled=False)
        assert unlabeled == 4
        stats = db.ground_truth_stats()
        row = next(s for s in stats["strata"] if s["stratum"] == "llm_accepted")
        assert row["total"] == 3 and row["labeled"] == 2
        assert row["agreement"] == pytest.approx(0.5)

    def test_unlabeled_stratum_reports_none_not_zero_agreement(self, db):
        # 0.0 would read as "everything the pipeline did here is wrong"; None reads as
        # "nobody has looked yet". They are not the same claim.
        row = next(s for s in db.ground_truth_stats()["strata"] if s["stratum"] == "reranker_accept")
        assert row["labeled"] == 0 and row["agreement"] is None

    def test_rebuilding_the_frame_preserves_existing_labels(self, db):
        db.save_label("gt0", "l0", "r0", "exact_match", "", "human")
        db.replace_ground_truth("gt-2", _gt_items())
        items, _ = db.query_ground_truth(labeled=True)
        assert [i["pair_id"] for i in items] == ["gt0"]


class TestReviewApiAdditions:
    @pytest.fixture
    def client(self, tmp_path):
        from matcher.review.server import create_app

        cfg = Config()
        cfg.data.state_db = str(tmp_path / "state.sqlite")
        cfg.data.output_root = str(tmp_path / "output")
        (tmp_path / "output" / "latest").mkdir(parents=True)
        db = StateDB(tmp_path / "state.sqlite")
        db.replace_ground_truth("gt-1", _gt_items())
        db.close()
        with TestClient(create_app(cfg)) as client:
            # Write endpoints refuse an unnamed browser; naming once here is what a real
            # reviewer does before their first click.
            client.post("/api/me", json={"reviewer": "Tester"})
            yield client

    def test_groundtruth_endpoints(self, client):
        body = client.get("/api/groundtruth?limit=2").json()
        assert body["total"] == 6 and len(body["items"]) == 2
        assert body["items"][0]["stratum"]
        strata = client.get("/api/groundtruth/stats").json()["strata"]
        assert {s["stratum"] for s in strata} == {"llm_accepted", "reranker_accept"}

    def test_label_then_undo(self, client):
        payload = {
            "pair_id": "gt0",
            "left_id": "l0",
            "right_id": "r0",
            "decision": "exact_match",
            "reviewer": "human",
        }
        assert client.post("/api/label", json=payload).json()["ok"]
        assert client.get("/api/groundtruth?labeled=no").json()["total"] == 5
        assert client.delete("/api/label/gt0").json()["removed"] is True
        assert client.get("/api/groundtruth?labeled=no").json()["total"] == 6
        # Undoing something that was never labelled must report False, not raise.
        assert client.delete("/api/label/gt0").json()["removed"] is False

    def test_pair_ids_containing_slashes_survive_the_delete_route(self, client):
        # Real pair ids are "shop:u:hash||shop:u:hash"; the :path converter is what keeps
        # a URL-encoded separator from 404ing.
        client.post(
            "/api/label",
            json={
                "pair_id": "a/b||c/d",
                "left_id": "a/b",
                "right_id": "c/d",
                "decision": "reject",
                "reviewer": "human",
            },
        )
        assert client.delete("/api/label/a/b||c/d").json()["removed"] is True


class TestPriceScaleAnomalies:
    """Three shops publish prices off by exactly 1000x. The export names them rather than
    rescaling on a guess, because a silently corrected price is indistinguishable from a
    real one and this codebase has already been bitten by silent corrections."""

    @staticmethod
    def _cluster(prices, cluster_id="c_1"):
        return {
            "cluster_id": cluster_id,
            "members": {
                shop: [{"id": f"{shop}:{cluster_id}", "price": price}]
                for shop, price in prices.items()
            },
        }

    def test_shop_scaled_down_by_a_thousand_is_flagged(self):
        from matcher.outputs.export_matches import _price_scale_anomalies

        clusters = [
            self._cluster({"broken": p / 1000, "a": p, "b": p * 1.05, "c": p * 0.97}, f"c_{i}")
            for i, p in enumerate(range(200, 200 + 30 * 7, 7))
        ]
        found = _price_scale_anomalies(clusters)
        assert "broken" in found
        assert "divided" in found["broken"]["reading"]
        assert {"a", "b", "c"}.isdisjoint(found)

    def test_a_genuinely_cheap_shop_is_not_flagged(self):
        """Undercutting peers by 40% is competition, not a unit error."""
        from matcher.outputs.export_matches import _price_scale_anomalies

        clusters = [
            self._cluster({"cheap": p * 0.6, "a": p, "b": p * 1.1, "c": p}, f"c_{i}")
            for i, p in enumerate(range(200, 200 + 30 * 7, 7))
        ]
        assert _price_scale_anomalies(clusters) == {}

    def test_too_few_observations_to_conclude_anything(self):
        from matcher.outputs.export_matches import _price_scale_anomalies

        clusters = [self._cluster({"broken": 0.5, "a": 500.0, "b": 510.0}, f"c_{i}") for i in range(4)]
        assert _price_scale_anomalies(clusters) == {}
