"""Route scored pairs: auto-accept, auto-reject, AI queue, or straight to human review.

Human labels always win over anything automated.
"""

from ..util import pair_id
from .rules import score_pair

LABEL_TO_EDGE = {
    "exact_match": "exact",
    "same_family": "family",
    "related": "related",
}


def route_pairs(candidates, products_by_id, labels, scoring_config, progress=None):
    """candidates: {(left_id, right_id): {"sources", "emb_sim", "bm25"}}

    Returns dict with:
      accepted: list of edges auto-accepted by rules
      family/related: label-driven edges
      rejected_count
      hard_rejects: (left, right) pairs ruled out by a human label or a hard rule
        conflict -- clustering constraints, not merely a statistic
      ai_queue: list of pair payloads needing AI adjudication
      scored_pairs: set of (l, r) keys that went through scoring (for the recall audit)
      labels_applied
    """
    accepted = []
    family = []
    related = []
    ai_queue = []
    scored_pairs = set()
    rejected = 0
    labels_applied = 0
    # Pairs a human or a hard rule conflict ruled out. Kept (not just counted) because
    # clustering needs them: without them, A-B and B-C accepted still merges an A-C that
    # was explicitly rejected.
    hard_rejects: list[tuple[str, str]] = []
    # Bootstrap training samples for the pair classifier: high-trust positives
    # (barcode / trusted-SKU fast paths) and hard-conflict negatives, both capped.
    bootstrap_positive: list[dict] = []
    bootstrap_negative: list[dict] = []
    bootstrap_cap = 20000

    auto_match = scoring_config.auto_match_threshold
    items = list(candidates.items())
    total = len(items)

    for done, ((left_id, right_id), evidence) in enumerate(items, 1):
        if progress and done % 20000 == 0:
            progress(done, total)
        left = products_by_id.get(left_id)
        right = products_by_id.get(right_id)
        if left is None or right is None:
            continue

        pid = pair_id(left_id, right_id)
        label = labels.get(pid)
        if label:
            labels_applied += 1
            decision = label["decision"]
            if decision == "reject":
                rejected += 1
                hard_rejects.append((left_id, right_id))
                continue
            if decision == "skip":
                continue
            edge = _edge(left_id, right_id, 1.0, "manual", [], sorted(evidence["sources"]))
            kind = LABEL_TO_EDGE.get(decision)
            if kind == "exact":
                accepted.append(edge)
            elif kind == "family":
                family.append(edge)
            elif kind == "related":
                related.append(edge)
            continue

        result = score_pair(left, right, emb_sim=evidence.get("emb_sim"), bm25=evidence.get("bm25"))
        scored_pairs.add((left_id, right_id))

        if result["decision"] == "match" and result["confidence"] >= auto_match:
            accepted.append(
                _edge(
                    left_id,
                    right_id,
                    result["confidence"],
                    result["method"],
                    result["conflicts"],
                    sorted(evidence["sources"]),
                )
            )
            if result["method"] in ("barcode", "sku") and len(bootstrap_positive) < bootstrap_cap:
                bootstrap_positive.append(
                    _training_payload(
                        pid, left_id, right_id, result, evidence, label=1, source=result["method"]
                    )
                )
        elif result["decision"] == "reject":
            rejected += 1
            # A hard conflict is a positive finding ("these differ in storage / model /
            # capacity"), unlike the confidence-floor branch below, which only means "not
            # enough evidence". Only the former is safe as a clustering constraint --
            # the floor rejects most of the corpus and would dissolve every cluster.
            hard_rejects.append((left_id, right_id))
            if len(bootstrap_negative) < bootstrap_cap:
                bootstrap_negative.append(
                    _training_payload(
                        pid, left_id, right_id, result, evidence, label=0, source="hard_conflict"
                    )
                )
        elif (
            result["confidence"] < scoring_config.auto_reject_threshold
            and "untrusted_sku" not in result["conflicts"]
        ):
            rejected += 1
        else:
            ai_queue.append(
                {
                    "pair_id": pid,
                    "left_id": left_id,
                    "right_id": right_id,
                    "rule_confidence": result["confidence"],
                    "rule_conflicts": result["conflicts"],
                    "matched_attributes": result["matched_attributes"],
                    "sources": sorted(evidence["sources"]),
                    "emb_sim": evidence.get("emb_sim"),
                    "bm25": evidence.get("bm25"),
                }
            )

    if progress:
        progress(total, total)

    return {
        "accepted": accepted,
        "family": family,
        "related": related,
        "ai_queue": ai_queue,
        "scored_pairs": scored_pairs,
        "rejected_count": rejected,
        "hard_rejects": hard_rejects,
        "labels_applied": labels_applied,
        "bootstrap_samples": bootstrap_positive + bootstrap_negative,
    }


def _training_payload(pid, left_id, right_id, result, evidence, label, source):
    """Pair payload shaped like an ai-queue entry so features can be computed uniformly."""
    return {
        "pair": {
            "pair_id": pid,
            "left_id": left_id,
            "right_id": right_id,
            "rule_confidence": result["confidence"],
            "rule_conflicts": result["conflicts"],
            "matched_attributes": result["matched_attributes"],
            "sources": sorted(evidence["sources"]),
            "emb_sim": evidence.get("emb_sim"),
            "bm25": evidence.get("bm25"),
        },
        "label": label,
        "source": source,
    }


def _edge(left_id, right_id, confidence, method, conflicts, sources):
    return {
        "left_id": left_id,
        "right_id": right_id,
        "confidence": round(float(confidence), 4),
        "method": method,
        "conflicts": list(conflicts),
        "sources": sources,
    }
