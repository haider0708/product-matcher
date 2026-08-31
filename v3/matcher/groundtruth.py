"""Build a stratified sampling frame for human ground-truth labelling.

Every precision figure this project has produced so far came from Opus judging the
reranker, or from Opus judging pairs Opus had already routed. Both are a model grading
itself or its own upstream, and a blind spot shared by the two tiers is invisible to
either. Nothing has been checked against a human.

This draws a fixed, reproducible sample spanning every route the pipeline takes -- not
just the review queue, which by construction contains only the pairs the pipeline was
already unsure about. Labelling the uncertain band tells you nothing about the confident
one, and the confident one is where the volume (and the 2026-08-30 failure) lived.

Strata are the pipeline's own decisions, so labelling the sample yields per-route
precision AND the two recall-facing numbers: how often `reranker_reject` and
`llm_rejected` threw away a real match. `wide_knn_unjudged` covers the pairs the
retriever never surfaced at all, which no route-based stratum can reach.

Reproducibility: selection is by SHA-256 of (sample_id, pair_id), so the same run and
seed always draw the same pairs, and the frame does not shift when the queue is rebuilt.
"""

import hashlib
import json
from pathlib import Path

import polars as pl

from .prompt_views import product_card
from .util import pair_id as make_pair_id

# Allocation targets per stratum. Deliberately not proportional to volume: a stratum
# with 250k pairs and one with 2k both need enough labels for a usable interval, and
# +-5% at 95% confidence needs roughly 100-150 labels regardless of population size.
# Routes that put products into clusters get the larger share, because a false accept
# is unrecoverable through union-find while a false reject only costs one match.
DEFAULT_ALLOCATION = {
    "llm_accepted": 90,
    "reranker_accept": 70,
    "rules_accept": 40,
    "llm_rejected": 70,
    "reranker_reject": 50,
    "review": 40,
    "llm_family": 20,
    "wide_knn_unjudged": 20,
}


def _stable_rank(sample_id, pair_key):
    """Deterministic pseudo-random ordering key. Same inputs -> same sample, always."""
    return hashlib.sha256(f"{sample_id}||{pair_key}".encode()).hexdigest()


def _take(rows, count, sample_id):
    """Draw `count` rows without replacement, deterministically."""
    ordered = sorted(rows, key=lambda row: _stable_rank(sample_id, row["pair_key"]))
    return ordered[:count]


def _load_products(artifacts):
    frame = pl.read_parquet(artifacts / "products.parquet")
    products = {}
    for row in frame.iter_rows(named=True):
        # polars round-trips the nested dict columns as JSON text.
        for key in ("attrs", "specifications", "identifiers"):
            value = row.get(key)
            if isinstance(value, str):
                try:
                    row[key] = json.loads(value)
                except json.JSONDecodeError:
                    row[key] = {}
        products[row["id"]] = row
    return products


def build_sample(cfg, db, sample_id="gt-1", allocation=None, extra_pairs=None, output_root=None):
    """Draw the sample, store it in `ground_truth`, and return a per-stratum summary.

    `extra_pairs`: optional list of {left_id, right_id, stratum, note} for strata that
    cannot be derived from the run artifacts -- notably `wide_knn_unjudged`, which comes
    from the recall probe because the pipeline has no record of pairs it never scored.
    """
    allocation = dict(allocation or DEFAULT_ALLOCATION)
    artifacts = Path(output_root or cfg.output_root) / "latest" / "artifacts"
    if not (artifacts / "pair_scores.parquet").exists():
        raise FileNotFoundError(f"no run artifacts under {artifacts}; run the pipeline first")

    products = _load_products(artifacts)
    clusters = pl.read_parquet(artifacts / "clusters.parquet", columns=["cluster_id", "product_id"])
    product_cluster = dict(zip(clusters["product_id"].to_list(), clusters["cluster_id"].to_list()))

    scores = pl.read_parquet(artifacts / "pair_scores.parquet")
    by_stratum = {}
    for row in scores.iter_rows(named=True):
        route = row["final_route"]
        if route not in allocation:
            continue
        row["pair_key"] = make_pair_id(row["left_id"], row["right_id"])
        by_stratum.setdefault(route, []).append(row)

    # Rules-accepted pairs never enter pair_scores (the fast paths short-circuit before
    # the cascade), so they come from the training table instead -- the only record that
    # a barcode/SKU accept happened at all.
    rules_rows = db._query(
        "SELECT pair_id, left_id, right_id, source FROM training_pairs "
        "WHERE source IN ('barcode','sku')"
    )
    by_stratum["rules_accept"] = [
        {
            "pair_key": row["pair_id"],
            "left_id": row["left_id"],
            "right_id": row["right_id"],
            "final_route": f"rules:{row['source']}",
            "rule_confidence": None,
            "reranker_score": None,
            "ai_relationship": None,
            "ai_confidence": None,
            "rule_conflicts": [],
        }
        for row in rules_rows
    ]

    for extra in extra_pairs or []:
        row = dict(extra)
        row["pair_key"] = make_pair_id(row["left_id"], row["right_id"])
        row.setdefault("final_route", row["stratum"])
        by_stratum.setdefault(row["stratum"], []).append(row)

    # A stratum can empty out when the pipeline changes -- vetoing the reranker's
    # auto-accepts retired `reranker_accept` entirely, and its 70 labels would otherwise
    # just evaporate, leaving a 400-pair plan that quietly draws 330. Its budget goes to
    # the strata that still exist, in proportion to what they were already allocated, so
    # the labelling effort stays the size it was planned to be.
    allocation = dict(allocation)
    orphaned = sum(target for name, target in allocation.items() if not by_stratum.get(name))
    if orphaned:
        live = {name: t for name, t in allocation.items() if by_stratum.get(name)}
        weight = sum(live.values()) or 1
        for name, target in live.items():
            allocation[name] = target + round(orphaned * target / weight)

    items, summary = [], []
    for stratum, target in allocation.items():
        rows = by_stratum.get(stratum, [])
        drawn = _take(rows, target, sample_id)
        for row in drawn:
            left, right = products.get(row["left_id"]), products.get(row["right_id"])
            if left is None or right is None:
                continue
            left_cluster = product_cluster.get(row["left_id"])
            items.append(
                {
                    "pair_id": row["pair_key"],
                    "stratum": stratum,
                    "left": product_card(left),
                    "right": product_card(right),
                    # The thing being tested. Same cluster == the pipeline claimed these
                    # are one product; everything else (family, related, rejected,
                    # never-seen) means it did not.
                    "pipeline_matched": bool(
                        left_cluster is not None and left_cluster == product_cluster.get(row["right_id"])
                    ),
                    "pipeline_route": row.get("final_route"),
                    "rule_confidence": row.get("rule_confidence"),
                    "rule_conflicts": list(row.get("rule_conflicts") or []),
                    "reranker_score": row.get("reranker_score"),
                    "ai_relationship": row.get("ai_relationship"),
                    "ai_confidence": row.get("ai_confidence"),
                    "note": row.get("note"),
                }
            )
        summary.append({"stratum": stratum, "population": len(rows), "requested": target, "drawn": len(drawn)})
        if len(drawn) < target:
            # Silent short-draws would inflate confidence in a stratum that was never
            # really sampled, so the shortfall is reported rather than absorbed.
            summary[-1]["shortfall"] = target - len(drawn)

    db.replace_ground_truth(sample_id, items)
    return {"sample_id": sample_id, "size": len(items), "strata": summary}
