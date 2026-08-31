"""Tests for the reranker routing, classifier training/bootstrap, and eval metrics."""

import numpy as np
import pytest

from matcher.config import ClassifierConfig
from matcher.score.classifier import (
    FEATURE_NAMES,
    PairClassifier,
    pair_features,
    route_by_classifier,
)
from matcher.score.reranker import Reranker, _sigmoid, route_by_reranker
from tests.conftest import make_product


def make_pair(pair_id="a||b", conflicts=None, **overrides):
    pair = {
        "pair_id": pair_id,
        "left_id": "shop_a:u:1",
        "right_id": "shop_b:u:2",
        "rule_confidence": 0.6,
        "rule_conflicts": conflicts or [],
        "matched_attributes": ["brand", "cpu"],
        "sources": ["emb", "brand_fp"],
        "emb_sim": 0.88,
        "bm25": 0.4,
    }
    pair.update(overrides)
    return pair


class TestRerankerModelIdentity:
    """`model` (identity, in the cache key) and `model_path` (where to load) are separate.

    They were one field, which put an absolute Windows path in the committed config: a
    fresh clone could not load the reranker at all, and changing the field to a portable
    hub id would have orphaned every already-computed score.
    """

    LEFT = {"content_hash": "aaa"}
    RIGHT = {"content_hash": "bbb"}

    def test_cache_key_ignores_where_the_weights_live(self):
        hub = Reranker("BAAI/bge-reranker-v2-m3")
        local = Reranker("BAAI/bge-reranker-v2-m3", model_path="/opt/models/bge")
        assert hub._cache_key(self.LEFT, self.RIGHT) == local._cache_key(self.LEFT, self.RIGHT)

    def test_scores_written_under_the_old_path_key_are_still_found(self):
        # What the pre-split code produced: the path WAS the identity.
        old = Reranker("/opt/models/bge")
        new = Reranker("BAAI/bge-reranker-v2-m3", model_path="/opt/models/bge")
        assert new._legacy_cache_key(self.LEFT, self.RIGHT) == old._cache_key(self.LEFT, self.RIGHT)
        assert new._cache_key(self.LEFT, self.RIGHT) != old._cache_key(self.LEFT, self.RIGHT)

    def test_no_legacy_key_without_a_local_path(self):
        assert Reranker("BAAI/bge-reranker-v2-m3")._legacy_cache_key(self.LEFT, self.RIGHT) is None

    def test_cache_key_is_order_independent(self):
        reranker = Reranker("BAAI/bge-reranker-v2-m3")
        assert reranker._cache_key(self.LEFT, self.RIGHT) == reranker._cache_key(self.RIGHT, self.LEFT)

    def test_missing_local_path_falls_back_to_the_hub(self, tmp_path):
        # The fresh-clone case: a config or .env naming a directory that is not there.
        missing = Reranker("BAAI/bge-reranker-v2-m3", model_path=str(tmp_path / "nope"))
        assert missing._weights_source() == "BAAI/bge-reranker-v2-m3"
        present = Reranker("BAAI/bge-reranker-v2-m3", model_path=str(tmp_path))
        assert present._weights_source() == str(tmp_path)


class TestRerankerRouting:
    def test_high_score_accepts(self):
        pairs = [make_pair()]
        accepted, rejected, remaining = route_by_reranker(
            pairs, {"a||b": 0.97}, accept_threshold=0.93, reject_threshold=0.10
        )
        assert len(accepted) == 1 and not rejected and not remaining
        assert accepted[0]["reranker_score"] == 0.97

    def test_low_score_rejects(self):
        pairs = [make_pair()]
        accepted, rejected, remaining = route_by_reranker(
            pairs, {"a||b": 0.05}, accept_threshold=0.93, reject_threshold=0.10
        )
        assert len(rejected) == 1 and not accepted and not remaining

    def test_middle_band_remains(self):
        pairs = [make_pair()]
        accepted, rejected, remaining = route_by_reranker(
            pairs, {"a||b": 0.5}, accept_threshold=0.93, reject_threshold=0.10
        )
        assert len(remaining) == 1 and not accepted and not rejected

    def test_hard_conflict_never_auto_accepts(self):
        pairs = [make_pair(conflicts=["ram_conflict"])]
        accepted, rejected, remaining = route_by_reranker(
            pairs, {"a||b": 0.99}, accept_threshold=0.93, reject_threshold=0.10
        )
        assert not accepted and len(remaining) == 1

    def test_missing_score_remains(self):
        pairs = [make_pair()]
        accepted, rejected, remaining = route_by_reranker(
            pairs, {}, accept_threshold=0.93, reject_threshold=0.10
        )
        assert len(remaining) == 1

    def test_sigmoid_normalizes_logits(self):
        logits = np.array([-4.0, 0.0, 6.0])
        out = _sigmoid(logits)
        assert 0 < out[0] < 0.05 and abs(out[1] - 0.5) < 1e-9 and out[2] > 0.95

    def test_sigmoid_passthrough_for_probabilities(self):
        probs = np.array([0.1, 0.5, 0.9])
        assert np.allclose(_sigmoid(probs), probs)


class TestPairFeatures:
    def test_feature_vector_shape_and_values(self):
        left = make_product()
        right = make_product(pid="shop_b:u:2", shop="shop_b", price=2600.0)
        pair = make_pair(reranker_score=0.8)
        features = pair_features(pair, left, right)
        assert len(features) == len(FEATURE_NAMES)
        by_name = dict(zip(FEATURE_NAMES, features))
        assert by_name["rule_confidence"] == 0.6
        assert by_name["same_brand"] == 1.0
        assert by_name["reranker_score"] == 0.8
        assert 0.9 < by_name["price_ratio"] <= 1.0
        assert by_name["title_jaccard"] == 1.0  # identical titles

    def test_missing_values_are_nan(self):
        left = make_product(price=None)
        right = make_product(pid="shop_b:u:2", shop="shop_b", price=None)
        pair = make_pair(emb_sim=None, bm25=None)
        by_name = dict(zip(FEATURE_NAMES, pair_features(pair, left, right)))
        assert np.isnan(by_name["price_ratio"])
        assert np.isnan(by_name["emb_sim"])
        assert np.isnan(by_name["reranker_score"])


class TestClassifier:
    def _training_data(self, n=400):
        rng = np.random.default_rng(7)
        features, labels = [], []
        for _ in range(n):
            label = int(rng.random() < 0.5)
            base = 0.8 if label else 0.2
            row = list(rng.normal(base, 0.08, len(FEATURE_NAMES)))
            features.append(row)
            labels.append(label)
        return features, labels

    def test_train_and_predict(self, tmp_path):
        config = ClassifierConfig(min_training_pairs=100)
        clf = PairClassifier(tmp_path, config)
        assert not clf.is_trained
        features, labels = self._training_data()
        metrics = clf.train(features, labels)
        assert metrics["trained"] is True
        assert metrics["val_auc"] > 0.9
        assert clf.is_trained
        # Reload from disk in a fresh instance.
        clf2 = PairClassifier(tmp_path, config)
        assert clf2.is_trained
        assert clf2.meta()["trained_on"] == len(labels)

    def test_train_refuses_imbalanced(self, tmp_path):
        clf = PairClassifier(tmp_path, ClassifierConfig())
        features = [[0.5] * len(FEATURE_NAMES)] * 200
        labels = [1] * 195 + [0] * 5
        metrics = clf.train(features, labels)
        assert metrics["trained"] is False

    def test_train_handles_json_nulls(self, tmp_path):
        clf = PairClassifier(tmp_path, ClassifierConfig(min_training_pairs=100))
        features, labels = self._training_data()
        features[0][0] = None  # JSON round-trip artifact
        metrics = clf.train(features, labels)
        assert metrics["trained"] is True

    def test_should_retrain_logic(self, tmp_path):
        config = ClassifierConfig(min_training_pairs=500, retrain_after_new_labels=50)
        clf = PairClassifier(tmp_path, config)
        assert not clf.should_retrain(total_samples=100, new_samples_since_train=100)
        assert clf.should_retrain(total_samples=600, new_samples_since_train=600)

    def test_route_by_classifier(self):
        pairs = [
            make_pair("p1"),
            make_pair("p2"),
            make_pair("p3"),
            make_pair("p4", conflicts=["storage_conflict"]),
        ]
        probs = {"p1": 0.99, "p2": 0.01, "p3": 0.5, "p4": 0.99}
        accepted, rejected, remaining = route_by_classifier(pairs, probs, 0.97, 0.03)
        assert [p["pair_id"] for p in accepted] == ["p1"]
        assert [p["pair_id"] for p in rejected] == ["p2"]
        assert {p["pair_id"] for p in remaining} == {"p3", "p4"}  # hard conflict blocked


class TestEvalMetrics:
    def test_metrics_math(self):
        from matcher.evaluation import _metrics

        # 2 TP, 1 FP, 1 FN (abstention on a positive), 1 TN
        predictions = [(1, 1), (1, 1), (0, 1), (1, None), (0, 0)]
        m = _metrics("test", predictions)
        assert m["support"] == 5 and m["decided"] == 4
        assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)

    def test_golden_set_and_evaluate(self, tmp_path):
        from matcher.config import Config
        from matcher.evaluation import build_golden_set, evaluate
        from matcher.state.db import StateDB

        db = StateDB(tmp_path / "state.sqlite")
        try:
            n_features = len(FEATURE_NAMES)
            rows = []
            for i in range(30):
                features = [0.9] * n_features if i % 2 == 0 else [0.1] * n_features
                label = 1 if i % 2 == 0 else 0
                source = "barcode" if label else "hard_conflict"
                rows.append((f"p{i}", f"l{i}", f"r{i}", features, label, source))
            # An untrusted source must be excluded from the golden set.
            rows.append(("px", "lx", "rx", [0.5] * n_features, 1, "llm_exact"))
            db.add_training_pairs(rows)

            golden = build_golden_set(db)
            assert len(golden) == 30
            cfg = Config()
            cfg.data.state_db = str(tmp_path / "state.sqlite")
            product_cluster = {f"l{i}": f"c{i}" for i in range(30)}
            for i in range(0, 30, 2):
                product_cluster[f"r{i}"] = f"c{i}"  # positives clustered together
            metrics = evaluate(cfg, db, product_cluster=product_cluster)
            layers = {m["layer"] for m in metrics}
            assert "rules" in layers and "reranker" in layers and "end_to_end" in layers
            e2e = next(m for m in metrics if m["layer"] == "end_to_end")
            assert e2e["precision"] == 1.0 and e2e["recall"] == 1.0
        finally:
            db.close()
