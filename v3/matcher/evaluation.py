"""Evaluation harness: measure precision/recall/F1 of every adjudication layer
against a golden set of trusted pairs.

Golden set composition:
  - positives: barcode / trusted-SKU exact matches (identifier ground truth)
  - negatives: hard-conflict rejects
  - all human review labels (authoritative, they override everything)

Layers are evaluated on the stored feature vectors (which include the reranker
score), plus end-to-end cluster membership from the latest run's artifacts.
"""

from pathlib import Path

from .score.classifier import FEATURE_NAMES, PairClassifier

TRUSTED_BOOTSTRAP_SOURCES = {"barcode", "sku", "hard_conflict"}

_RULE_CONF = FEATURE_NAMES.index("rule_confidence")
_RERANK = FEATURE_NAMES.index("reranker_score")


def build_golden_set(db):
    """Returns list of {pair_id, left_id, right_id, features, label, source}."""
    golden = []
    with db._lock:
        rows = db._conn.execute(
            "SELECT pair_id, left_id, right_id, features_json, label, source FROM training_pairs"
        ).fetchall()
    from .util import loads

    human_labels = db.load_labels()
    for row in rows:
        source = row["source"]
        if source not in TRUSTED_BOOTSTRAP_SOURCES and not source.startswith("human"):
            continue
        golden.append(
            {
                "pair_id": row["pair_id"],
                "left_id": row["left_id"],
                "right_id": row["right_id"],
                "features": loads(row["features_json"]),
                "label": int(row["label"]),
                "source": source,
            }
        )
    seen = {g["pair_id"] for g in golden}
    # Human labels are ground truth even without stored features.
    for pair_id, label in human_labels.items():
        if pair_id in seen:
            continue
        decision = label.get("decision")
        if decision not in ("exact_match", "reject"):
            continue
        golden.append(
            {
                "pair_id": pair_id,
                "left_id": label.get("left_id"),
                "right_id": label.get("right_id"),
                "features": None,
                "label": 1 if decision == "exact_match" else 0,
                "source": "human_label",
            }
        )
    return golden


def _metrics(name, predictions):
    """predictions: list of (label, predicted or None). Abstentions hurt recall only."""
    tp = fp = fn = tn = 0
    decided = 0
    for label, predicted in predictions:
        if predicted is None:
            if label == 1:
                fn += 1
            continue
        decided += 1
        if predicted == 1 and label == 1:
            tp += 1
        elif predicted == 1 and label == 0:
            fp += 1
        elif predicted == 0 and label == 1:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    return {
        "layer": name,
        "support": len(predictions),
        "decided": decided,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def evaluate(cfg, db, product_cluster=None, output_root=None):
    """Compute per-layer metrics over the golden set. Returns list of metric dicts.

    `product_cluster` (product_id -> cluster_id) evaluates end-to-end in-process;
    otherwise it is read from the latest run's parquet artifacts.
    """
    golden = build_golden_set(db)
    if not golden:
        return []
    with_features = [g for g in golden if g["features"]]

    results = []

    # --- rules layer: auto-match threshold on rule confidence ---
    rule_preds: list[tuple[int, int | None]] = []
    for g in with_features:
        conf = g["features"][_RULE_CONF]
        if conf is None:
            rule_preds.append((g["label"], None))
        elif conf >= cfg.scoring.auto_match_threshold:
            rule_preds.append((g["label"], 1))
        elif conf <= cfg.scoring.auto_reject_threshold:
            rule_preds.append((g["label"], 0))
        else:
            rule_preds.append((g["label"], None))
    results.append(_metrics("rules", rule_preds))

    # --- reranker layer ---
    rerank_preds: list[tuple[int, int | None]] = []
    for g in with_features:
        score = g["features"][_RERANK]
        if score is None:
            rerank_preds.append((g["label"], None))
        elif score >= cfg.reranker.accept_threshold:
            rerank_preds.append((g["label"], 1))
        elif score <= cfg.reranker.reject_threshold:
            rerank_preds.append((g["label"], 0))
        else:
            rerank_preds.append((g["label"], None))
    results.append(_metrics("reranker", rerank_preds))

    # --- classifier layer ---
    classifier = PairClassifier(Path(cfg.state_db_path).parent / "models", cfg.classifier)
    booster = classifier._load()
    if booster is not None and with_features:
        import numpy as np

        X = np.asarray(
            [[np.nan if v is None else float(v) for v in g["features"]] for g in with_features],
            dtype=np.float64,
        )
        probabilities = booster.predict(X)
        clf_preds: list[tuple[int, int | None]] = []
        for g, prob in zip(with_features, probabilities):
            if prob >= cfg.classifier.accept_threshold:
                clf_preds.append((g["label"], 1))
            elif prob <= cfg.classifier.reject_threshold:
                clf_preds.append((g["label"], 0))
            else:
                clf_preds.append((g["label"], None))
        results.append(_metrics("classifier", clf_preds))

    # --- end-to-end: same-cluster membership in the latest run ---
    if product_cluster is None:
        clusters_path = Path(output_root or cfg.output_root) / "latest" / "artifacts" / "clusters.parquet"
        if clusters_path.exists():
            import polars as pl

            frame = pl.read_parquet(clusters_path, columns=["cluster_id", "product_id"])
            product_cluster = dict(zip(frame["product_id"].to_list(), frame["cluster_id"].to_list()))
    if product_cluster:
        e2e_preds: list[tuple[int, int | None]] = []
        for g in golden:
            if not g["left_id"] or not g["right_id"]:
                continue
            left_cluster = product_cluster.get(g["left_id"])
            right_cluster = product_cluster.get(g["right_id"])
            predicted = 1 if left_cluster is not None and left_cluster == right_cluster else 0
            e2e_preds.append((g["label"], predicted))
        if e2e_preds:
            results.append(_metrics("end_to_end", e2e_preds))

    db.save_eval_metrics("latest", results)
    return results
