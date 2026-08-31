"""Exporter output structure and AI schema validation."""

import json

from conftest import make_product

from matcher.ai.schemas import extract_json, parse_batch_response, validate_judgement
from matcher.outputs.exporter import build_unmatched, export_run


def test_validate_judgement_good():
    ok, normalized = validate_judgement(
        {"relationship": "exact_match", "confidence": 0.97, "reason": "same model", "conflicts": []}
    )
    assert ok
    assert normalized["relationship"] == "exact_match"


def test_validate_judgement_bad():
    ok, errors = validate_judgement({"relationship": "maybe", "confidence": "high"})
    assert not ok
    assert len(errors) == 2


def test_validate_judgement_terse_keys():
    """The live prompt asks for {"rel", "conf"}; the long keys stay readable for cached verdicts."""
    ok, normalized = validate_judgement({"rel": "reject", "conf": 0.88})
    assert ok
    assert normalized["relationship"] == "reject"
    assert normalized["confidence"] == 0.88
    # Nothing is requested any more, so both are absent rather than invalid.
    assert normalized["reason"] == ""
    assert normalized["conflicts"] == []


def test_validate_judgement_accepts_percent_confidence():
    """Re-sending a whole batch costs more than reading 95 as 0.95."""
    ok, normalized = validate_judgement({"rel": "exact_match", "conf": 95})
    assert ok
    assert normalized["confidence"] == 0.95


def test_extract_json_from_fenced_and_noisy():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"items": [{"x": 2}]} hope it helps') == {"items": [{"x": 2}]}
    assert extract_json("no json here") is None


def test_parse_batch_response_filters_invalid():
    text = json.dumps(
        {
            "items": [
                {
                    "pair_id": "p1",
                    "relationship": "exact_match",
                    "confidence": 0.95,
                    "reason": "ok",
                    "conflicts": [],
                },
                {
                    "pair_id": "p2",
                    "relationship": "banana",
                    "confidence": 0.5,
                    "reason": "?",
                    "conflicts": [],
                },
                {
                    "pair_id": "unknown",
                    "relationship": "reject",
                    "confidence": 0.9,
                    "reason": "x",
                    "conflicts": [],
                },
            ]
        }
    )
    parsed = parse_batch_response(text, ["p1", "p2"])
    assert set(parsed) == {"p1"}


def test_parse_batch_response_maps_indices_to_pair_ids():
    """The live prompt numbers pairs 1..n instead of echoing 60-char pair_ids back."""
    text = json.dumps(
        {
            "items": [
                {"id": 1, "rel": "exact_match", "conf": 0.95},
                {"id": 3, "rel": "reject", "conf": 0.9},
            ]
        }
    )
    parsed = parse_batch_response(text, ["p1", "p2", "p3"])
    assert parsed["p1"]["relationship"] == "exact_match"
    assert parsed["p3"]["relationship"] == "reject"
    assert "p2" not in parsed  # unanswered pairs are re-asked, not guessed


def test_parse_batch_response_drops_out_of_range_index():
    """An index past the end of the batch would otherwise mislabel a real product."""
    text = json.dumps({"items": [{"id": 7, "rel": "exact_match", "conf": 0.99}]})
    assert parse_batch_response(text, ["p1", "p2"]) == {}


def test_export_run_writes_all_artifacts(tmp_path):
    summary = {"run_id": "run_test", "products": 2, "spend_usd": 0.0}
    run_dir = export_run(
        tmp_path,
        "run_test",
        summary,
        clusters=[],
        families=[],
        related_edges=[],
        unmatched=[],
        review_queue=[],
        consumption=[],
        quarantine_count=0,
        suspicious_clusters=[],
    )
    expected = {
        "matched_products.json",
        "product_families.json",
        "related_products.json",
        "unmatched_products.json",
        "review_queue.json",
        "run_summary.json",
        "consumption.json",
        "suspicious_clusters.json",
        "run_report.html",
    }
    assert expected <= {p.name for p in run_dir.iterdir()}
    latest = tmp_path / "latest"
    assert (latest / "run_summary.json").exists()
    assert "Product Matcher v3" in (run_dir / "run_report.html").read_text(encoding="utf-8")


def test_build_unmatched_includes_reason():
    products = [make_product(pid="a:1", shop="shop_a"), make_product(pid="b:1", shop="shop_b")]
    unmatched = build_unmatched(
        products,
        matched_ids={"a:1"},
        neighbor_evidence={
            "b:1": {
                "reason": "best_neighbor_judged_not_a_match",
                "neighbor": {"id": "a:1", "similarity": 0.9},
            }
        },
    )
    assert len(unmatched) == 1
    assert unmatched[0]["id"] == "b:1"
    assert unmatched[0]["reason"] == "best_neighbor_judged_not_a_match"
    assert unmatched[0]["best_neighbor"]["id"] == "a:1"


def test_review_queue_reports_what_the_cap_dropped():
    """The cap sorts by rule_confidence, so the tail it cuts is the most ambiguous end.

    Truncating silently made a 91,992-pair backlog read as exactly 50,000 in every artifact.
    """
    from conftest import make_product
    from matcher.pipeline import _build_review_queue

    products, pairs = {}, {}
    for i in range(5):
        left = make_product(pid=f"a:{i}", shop="shop_a")
        right = make_product(pid=f"b:{i}", shop="shop_b")
        products[left["id"]] = left
        products[right["id"]] = right
        pairs[f"p{i}"] = {
            "left_id": left["id"],
            "right_id": right["id"],
            "rule_confidence": i / 10.0,
            "review_reason": "ai_uncertain",
        }

    queue, dropped = _build_review_queue(pairs, products, max_items=2)
    assert len(queue) == 2
    assert dropped == 3
    # Highest rule_confidence survives the cut.
    assert [p["rule_confidence"] for p in queue] == [0.4, 0.3]

    queue, dropped = _build_review_queue(pairs, products, max_items=99)
    assert len(queue) == 5 and dropped == 0


def test_evidence_summary_flags_price_gap_and_conflicts():
    """Reviewers get context from signals already computed, not from billed prose."""
    from conftest import make_product
    from matcher.prompt_views import review_pair_view

    left = make_product(pid="a:1", shop="shop_a", brand="lenovo", price=179.0)
    right = make_product(pid="b:1", shop="shop_b", brand="lenovo", price=49.0)
    view = review_pair_view(
        "a:1||b:1",
        {
            "left_id": "a:1",
            "right_id": "b:1",
            "rule_conflicts": ["sourcing_conflict"],
            "matched_attributes": ["power_w"],
            "emb_sim": 0.964,
            "ai_judgement": {"relationship": "exact_match", "confidence": 0.88},
        },
        left,
        right,
    )
    summary = view["evidence_summary"]
    assert "sourcing_conflict" in summary
    assert "3.7x apart" in summary  # 179/49
    assert "same brand (lenovo)" in summary
    assert "exact_match at 0.88" in summary
    assert "0.964" in summary


def test_evidence_summary_survives_missing_signals():
    from conftest import make_product
    from matcher.prompt_views import review_pair_view

    left = make_product(pid="a:1", shop="shop_a", brand="", price=None)
    right = make_product(pid="b:1", shop="shop_b", brand="", price=None)
    view = review_pair_view("a:1||b:1", {"left_id": "a:1", "right_id": "b:1"}, left, right)
    assert isinstance(view["evidence_summary"], str)
