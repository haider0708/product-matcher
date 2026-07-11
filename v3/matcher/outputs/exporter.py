"""Final clean outputs for a run: JSON + Parquet artifacts + self-contained HTML report."""

import shutil
from pathlib import Path

from .. import artifacts
from ..util import write_json
from .analytics import compute_analytics
from .report import render_report


def export_run(
    output_root,
    run_id,
    summary,
    clusters,
    families,
    related_edges,
    unmatched,
    review_queue,
    consumption,
    quarantine_count,
    suspicious_clusters,
    products=None,
    pair_score_rows=None,
):
    run_dir = Path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    write_json(run_dir / "matched_products.json", clusters)
    write_json(run_dir / "product_families.json", families)
    write_json(run_dir / "related_products.json", related_edges)
    write_json(run_dir / "unmatched_products.json", unmatched)
    write_json(run_dir / "review_queue.json", review_queue)
    write_json(run_dir / "run_summary.json", summary)
    write_json(run_dir / "consumption.json", consumption)
    write_json(run_dir / "suspicious_clusters.json", suspicious_clusters)

    # Columnar artifacts for DuckDB / downstream analytics.
    artifact_dir = run_dir / "artifacts"
    artifacts.write_clusters(artifact_dir / "clusters.parquet", clusters)
    artifacts.write_unmatched(artifact_dir / "unmatched.parquet", unmatched)
    if products is not None:
        artifacts.write_products(artifact_dir / "products.parquet", products)
    if pair_score_rows:
        artifacts.write_pair_scores(artifact_dir / "pair_scores.parquet", pair_score_rows)

    analytics = compute_analytics(artifact_dir)
    write_json(run_dir / "analytics.json", analytics)

    report_html = render_report(
        summary, consumption, clusters, families, review_queue, suspicious_clusters, analytics
    )
    (run_dir / "run_report.html").write_text(report_html, encoding="utf-8")

    latest_dir = Path(output_root) / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    shutil.copytree(run_dir, latest_dir)

    return run_dir


def build_unmatched(products, matched_ids, neighbor_evidence):
    """Unmatched products with the reason and their best remaining neighbor (for transparency)."""
    unmatched = []
    for product in products:
        if product["id"] in matched_ids:
            continue
        neighbor = neighbor_evidence.get(product["id"])
        unmatched.append(
            {
                "id": product["id"],
                "shop": product["shop"],
                "title": product["title"],
                "url": product.get("url"),
                "brand": product.get("normalized_brand") or product.get("brand"),
                "sku": product.get("sku"),
                "price": product.get("price"),
                "reason": neighbor["reason"] if neighbor else "no_cross_shop_neighbor_above_threshold",
                "best_neighbor": neighbor.get("neighbor") if neighbor else None,
            }
        )
    return sorted(unmatched, key=lambda p: (p["shop"], str(p["title"])))
