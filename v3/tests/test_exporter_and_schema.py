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
    ok, errors = validate_judgement({"relationship": "maybe", "confidence": 2, "reason": 5})
    assert not ok
    assert len(errors) == 3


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
