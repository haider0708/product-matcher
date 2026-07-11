"""LightGBM pair classifier: learns from ground-truth bootstrap (barcode/SKU
matches, hard-conflict rejects), human labels, and high-confidence LLM
judgements. Sits between the reranker and the LLM tier.
"""

import json
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "rule_confidence",
    "emb_sim",
    "bm25",
    "reranker_score",
    "title_jaccard",
    "price_ratio",
    "same_brand",
    "both_have_brand",
    "n_conflicts",
    "n_hard_conflicts",
    "n_matched_attrs",
    "n_sources",
    "shared_model_token",
    "bundle_conflict",
    "ram_conflict",
    "storage_conflict",
    "color_conflict",
]

LABEL_SOURCES_POSITIVE = {"barcode", "sku", "human_exact", "llm_exact"}


def pair_features(pair, left, right):
    """Feature vector (list of floats, NaN for missing) for one candidate pair."""
    conflicts = set(pair.get("rule_conflicts") or [])
    from .rules import HARD_CONFLICTS

    left_tokens = set(left.get("title_tokens") or ())
    right_tokens = set(right.get("title_tokens") or ())
    jaccard = (
        len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
        if left_tokens and right_tokens
        else np.nan
    )

    lp, rp = left.get("price"), right.get("price")
    price_ratio = min(lp, rp) / max(lp, rp) if lp and rp and lp > 0 and rp > 0 else np.nan

    lb, rb = left.get("normalized_brand"), right.get("normalized_brand")
    left_models = set((left.get("attrs") or {}).get("model_tokens") or ())
    right_models = set((right.get("attrs") or {}).get("model_tokens") or ())

    return [
        _f(pair.get("rule_confidence")),
        _f(pair.get("emb_sim")),
        _f(pair.get("bm25")),
        _f(pair.get("reranker_score")),
        _f(jaccard),
        _f(price_ratio),
        1.0 if lb and lb == rb else 0.0,
        1.0 if lb and rb else 0.0,
        float(len(conflicts)),
        float(len(conflicts & HARD_CONFLICTS)),
        float(len(pair.get("matched_attributes") or ())),
        float(len(pair.get("sources") or ())),
        1.0 if left_models & right_models else 0.0,
        1.0 if "bundle_marker" in conflicts else 0.0,
        1.0 if "ram_conflict" in conflicts else 0.0,
        1.0 if "storage_conflict" in conflicts else 0.0,
        1.0 if "color_conflict" in conflicts else 0.0,
    ]


def _f(value):
    return float(value) if value is not None else np.nan


class PairClassifier:
    def __init__(self, model_dir, config):
        self.model_dir = Path(model_dir)
        self.config = config
        self.model_path = self.model_dir / "pair_classifier.txt"
        self.meta_path = self.model_dir / "pair_classifier.meta.json"
        self._booster = None

    @property
    def is_trained(self):
        return self.model_path.exists()

    def _load(self):
        if self._booster is None and self.model_path.exists():
            import lightgbm as lgb

            self._booster = lgb.Booster(model_file=str(self.model_path))
        return self._booster

    def meta(self):
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {}

    def should_retrain(self, total_samples, new_samples_since_train):
        if total_samples < self.config.min_training_pairs:
            return False
        if not self.is_trained:
            return True
        return new_samples_since_train >= self.config.retrain_after_new_labels

    def train(self, features, labels):
        """features: 2D list/array; labels: 0/1. Returns training metrics dict."""
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split

        # JSON round-trips NaN as null; restore missing markers.
        X = np.asarray(
            [[np.nan if v is None else float(v) for v in row] for row in features],
            dtype=np.float64,
        )
        y = np.asarray(labels, dtype=np.int32)
        positives = int(y.sum())
        if positives < 50 or (len(y) - positives) < 50:
            return {"trained": False, "reason": "insufficient class balance"}

        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
        train_set = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_NAMES)
        val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)
        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.06,
            "num_leaves": 31,
            "min_data_in_leaf": 40,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "verbose": -1,
            "seed": 42,
        }
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=400,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        auc = float(roc_auc_score(y_val, booster.predict(X_val)))

        self.model_dir.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(self.model_path))
        meta = {
            "trained_on": len(y),
            "positives": positives,
            "val_auc": round(auc, 4),
            "features": FEATURE_NAMES,
            "best_iteration": booster.best_iteration,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._booster = booster
        return {"trained": True, **meta}

    def predict(self, pairs, products_by_id):
        """Returns {pair_id: probability} for pairs; empty dict if untrained."""
        booster = self._load()
        if booster is None or not pairs:
            return {}
        X = np.asarray(
            [
                pair_features(pair, products_by_id[pair["left_id"]], products_by_id[pair["right_id"]])
                for pair in pairs
            ],
            dtype=np.float64,
        )
        probabilities = booster.predict(X)
        return {pair["pair_id"]: float(prob) for pair, prob in zip(pairs, probabilities)}


def route_by_classifier(pairs, probabilities, accept_threshold, reject_threshold):
    """Split pairs into (accepted, rejected, remaining). Blocking conflicts never auto-accept."""
    from .reranker import BLOCKING_CONFLICTS

    accepted, rejected, remaining = [], [], []
    for pair in pairs:
        prob = probabilities.get(pair["pair_id"])
        if prob is None:
            remaining.append(pair)
            continue
        pair["classifier_prob"] = round(prob, 4)
        blocked = set(pair.get("rule_conflicts") or []) & BLOCKING_CONFLICTS
        if prob >= accept_threshold and not blocked:
            accepted.append(pair)
        elif prob <= reject_threshold:
            rejected.append(pair)
        else:
            remaining.append(pair)
    return accepted, rejected, remaining
