"""Evaluation harness: measure precision/recall/F1 of every adjudication layer.

Two label tiers, kept strictly apart because they are not equally trustworthy:

  gold   - barcode / trusted-SKU identity, hard-conflict rejects, and human review
           labels. Ground truth. Human labels override everything.
  silver - Opus adjudication verdicts (`llm_exact` / `llm_reject`). NOT ground truth:
           scoring the reranker against these is one model grading another, and a
           systematic blind spot shared by both is invisible to it. Reported because
           it is the only label set that covers the reranker at all, and labelled
           `silver_llm` everywhere so no reader mistakes it for measurement.

The 2026-08-30 postmortem: the golden set was gold-only, and gold rows come from the
rules fast paths (barcode/SKU/hard-conflict), which short-circuit BEFORE the reranker
runs. So every gold row carries `reranker_score = None`, the reranker abstained on
100% of its support, and the harness printed `decided 0, recall 0.0` for the tier that
was producing 82% of all cluster edges at roughly a third error. Abstention read as
innocence. Two things stop that recurring: silver labels give the reranker real
coverage, and every layer now reports `coverage` plus a loud `blind` flag when it
decided nothing.
"""

from pathlib import Path

from .score.classifier import FEATURE_NAMES, PairClassifier

TRUSTED_BOOTSTRAP_SOURCES = {"barcode", "sku", "hard_conflict"}
# LLM adjudication writes these two sources into training_pairs.
SILVER_SOURCES = {"llm_exact": 1, "llm_reject": 0}

# Thresholds the reranker sweep reports. The point is to show the whole precision curve
# rather than the single configured cut, so that choosing a threshold is an act of
# reading a table instead of an act of faith.
RERANKER_SWEEP = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999)

_RULE_CONF = FEATURE_NAMES.index("rule_confidence")
_RERANK = FEATURE_NAMES.index("reranker_score")


def _rows_for_sources(db, predicate):
    """Load training_pairs whose `source` satisfies `predicate`."""
    from .util import loads

    with db._lock:
        rows = db._conn.execute(
            "SELECT pair_id, left_id, right_id, features_json, label, source FROM training_pairs"
        ).fetchall()
    return [
        {
            "pair_id": row["pair_id"],
            "left_id": row["left_id"],
            "right_id": row["right_id"],
            "features": loads(row["features_json"]),
            "label": int(row["label"]),
            "source": row["source"],
        }
        for row in rows
        if predicate(row["source"])
    ]


# How a human decision maps onto the binary "is this the SAME product" question.
# `same_family` and `related` are positive statements that it is NOT -- a reviewer who
# picked them looked at the pair and ruled out identity -- so they are true negatives,
# matching how the clusterer now treats them (both are cannot-link constraints). `skip`
# is an abstention and carries no label at all.
HUMAN_GOLD_LABELS = {"exact_match": 1, "reject": 0, "same_family": 0, "related": 0}


def build_golden_set(db):
    """Gold labels only: identifier matches, hard-conflict rejects, human decisions.

    Returns list of {pair_id, left_id, right_id, features, label, source}.
    """
    # Resolved BEFORE the training rows so that a human decision cannot be shadowed by
    # one. `training_pairs.pair_id` is a primary key, so a barcode/SKU bootstrap row and
    # a reviewer's verdict on the same pair collide; the old code added the training row
    # first and then skipped the human label because its pair_id was already `seen`. A
    # reviewer rejecting a bad SKU match was silently overruled by the very row they were
    # correcting, and the pair then counted as a true positive for the rules tier -- the
    # one tier a human is most likely to be contradicting.
    human_labels = {}
    for pair_id, label in db.load_labels().items():
        gold = HUMAN_GOLD_LABELS.get(label.get("decision"))
        if gold is not None:
            human_labels[pair_id] = (gold, label)

    golden = []
    for row in _rows_for_sources(
        db, lambda source: source in TRUSTED_BOOTSTRAP_SOURCES or source.startswith("human")
    ):
        override = human_labels.get(row["pair_id"])
        if override and override[0] != row["label"]:
            # Keep the stored features -- the evaluator needs them and the human label
            # has none -- but take the label from the human and record the disagreement
            # in `source`, so a tier being graded against a corrected row is visible.
            row = {**row, "label": override[0], "source": f"human_override:{row['source']}"}
        golden.append(row)

    seen = {g["pair_id"] for g in golden}
    # Human labels are ground truth even without stored features.
    for pair_id, (gold, label) in human_labels.items():
        if pair_id in seen:
            continue
        golden.append(
            {
                "pair_id": pair_id,
                "left_id": label.get("left_id"),
                "right_id": label.get("right_id"),
                "features": None,
                "label": gold,
                "source": "human_label",
            }
        )
    return golden


def build_silver_set(db):
    """Opus verdicts as labels. Covers the reranker; is not ground truth."""
    human = db.load_labels()
    silver = []
    for row in _rows_for_sources(db, lambda source: source in SILVER_SOURCES):
        # A human decision on the same pair outranks the model's, and would otherwise
        # be double-counted: it is already in the gold set.
        if row["pair_id"] in human:
            continue
        silver.append(row)
    return silver


def _metrics(name, predictions, label_tier="gold"):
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
    support = len(predictions)
    result = {
        "layer": name,
        "label_tier": label_tier,
        "support": support,
        "decided": decided,
        # The number the old harness never printed. A layer that abstains on everything
        # scores no errors, which is indistinguishable from a layer that makes none.
        "coverage": round(decided / support, 4) if support else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }
    if support and not decided:
        result["blind"] = True
        result["note"] = (
            f"{name} decided 0 of {support:,} labelled pairs -- this layer is UNMEASURED, "
            "not clean. Check that the label set covers pairs this layer actually scores."
        )
    return result


def _rule_predictions(rows, cfg):
    predictions = []
    for row in rows:
        conf = row["features"][_RULE_CONF] if row["features"] else None
        if conf is None:
            predictions.append((row["label"], None))
        elif conf >= cfg.scoring.auto_match_threshold:
            predictions.append((row["label"], 1))
        elif conf <= cfg.scoring.auto_reject_threshold:
            predictions.append((row["label"], 0))
        else:
            predictions.append((row["label"], None))
    return predictions


def _reranker_predictions(rows, accept, reject):
    predictions = []
    for row in rows:
        score = row["features"][_RERANK] if row["features"] else None
        if score is None:
            predictions.append((row["label"], None))
        elif score >= accept:
            predictions.append((row["label"], 1))
        elif score <= reject:
            predictions.append((row["label"], 0))
        else:
            predictions.append((row["label"], None))
    return predictions


def _reranker_sweep(rows, reject_threshold, label_tier):
    """Precision of an accept-at-T rule for each T, over rows that carry a score.

    Only the accept side varies -- this table exists to answer "what does raising the
    gate buy?", which is the question that went unasked for the whole first run.
    """
    scored = [r for r in rows if r["features"] and r["features"][_RERANK] is not None]
    if not scored:
        return []
    sweep = []
    for threshold in RERANKER_SWEEP:
        accepted = [r for r in scored if r["features"][_RERANK] >= threshold]
        positives = sum(1 for r in accepted if r["label"] == 1)
        sweep.append(
            {
                "threshold": threshold,
                "accepted": len(accepted),
                "accepted_share": round(len(accepted) / len(scored), 4),
                "precision": round(positives / len(accepted), 4) if accepted else None,
                "false_accepts": len(accepted) - positives,
            }
        )
    return [
        {
            "layer": "reranker_threshold_sweep",
            "label_tier": label_tier,
            "support": len(scored),
            "reject_threshold": reject_threshold,
            "sweep": sweep,
            # Read this before trusting the numbers above. Silver labels exist only for
            # pairs that REACHED the adjudicator, and a pair reaches it by not being
            # auto-accepted -- so a high-scoring pair is in this set mainly because a hard
            # rule conflict blocked its auto-accept. That is a different population from
            # the clean high-scorers the threshold actually governs, and it biases the top
            # buckets optimistic. The sweep only describes the real accept band once every
            # reranker-scored pair carries a verdict, i.e. after a run with the accept gate
            # set out of reach. Believing an unrepresentative slice is the original bug.
            "selection_bias": (
                "conditioned on pairs routed to the LLM; high-score buckets are dominated "
                "by conflict-blocked pairs and are not representative of clean auto-accepts"
            ),
        }
    ]


def _classifier_predictions(rows, cfg):
    classifier = PairClassifier(Path(cfg.state_db_path).parent / "models", cfg.classifier)
    booster = classifier._load()
    scored = [r for r in rows if r["features"]]
    if booster is None or not scored:
        return None
    import numpy as np

    features = np.asarray(
        [[np.nan if v is None else float(v) for v in r["features"]] for r in scored],
        dtype=np.float64,
    )
    predictions = []
    for row, prob in zip(scored, booster.predict(features)):
        if prob >= cfg.classifier.accept_threshold:
            predictions.append((row["label"], 1))
        elif prob <= cfg.classifier.reject_threshold:
            predictions.append((row["label"], 0))
        else:
            predictions.append((row["label"], None))
    return predictions


def _end_to_end_predictions(rows, product_cluster):
    predictions = []
    for row in rows:
        if not row.get("left_id") or not row.get("right_id"):
            continue
        left = product_cluster.get(row["left_id"])
        right = product_cluster.get(row["right_id"])
        predictions.append((row["label"], 1 if left is not None and left == right else 0))
    return predictions


def evaluate(cfg, db, product_cluster=None, output_root=None):
    """Compute per-layer metrics over both label tiers. Returns list of metric dicts.

    `product_cluster` (product_id -> cluster_id) evaluates end-to-end in-process;
    otherwise it is read from the latest run's parquet artifacts.
    """
    tiers = [("gold", build_golden_set(db)), ("silver_llm", build_silver_set(db))]
    if not any(rows for _, rows in tiers):
        return []

    if product_cluster is None:
        clusters_path = Path(output_root or cfg.output_root) / "latest" / "artifacts" / "clusters.parquet"
        if clusters_path.exists():
            import polars as pl

            frame = pl.read_parquet(clusters_path, columns=["cluster_id", "product_id"])
            product_cluster = dict(zip(frame["product_id"].to_list(), frame["cluster_id"].to_list()))

    results = []
    for label_tier, rows in tiers:
        if not rows:
            continue
        rules_metrics = _metrics("rules", _rule_predictions(rows, cfg), label_tier)
        if label_tier == "gold":
            # Circular by construction, and worth saying so: gold rows other than human
            # labels ARE rules decisions (barcode/SKU accepts, hard-conflict rejects), so
            # this measures whether the rules agree with themselves. Only the human-label
            # share of the gold set carries independent information.
            human = sum(1 for r in rows if str(r["source"]).startswith("human"))
            rules_metrics["note"] = (
                f"circular: {len(rows) - human:,} of {len(rows):,} gold labels are rules "
                f"decisions; only {human:,} human labels are independent"
            )
        results.append(rules_metrics)
        results.append(
            _metrics(
                "reranker",
                _reranker_predictions(rows, cfg.reranker.accept_threshold, cfg.reranker.reject_threshold),
                label_tier,
            )
        )
        results.extend(_reranker_sweep(rows, cfg.reranker.reject_threshold, label_tier))
        classifier_predictions = _classifier_predictions(rows, cfg)
        if classifier_predictions:
            results.append(_metrics("classifier", classifier_predictions, label_tier))
        if product_cluster:
            e2e = _end_to_end_predictions(rows, product_cluster)
            if e2e:
                results.append(_metrics("end_to_end", e2e, label_tier))

    db.save_eval_metrics("latest", results)
    return results
