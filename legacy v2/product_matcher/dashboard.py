import html
from collections import Counter
from pathlib import Path


def write_dashboard(root, summary, clusters, families, reviews, benchmark_results=None):
    root = Path(root)
    conflicts = Counter(conflict for item in reviews for conflict in item.get("conflicts", []))
    largest_clusters = sorted(
        clusters,
        key=lambda cluster: sum(len(values) for values in cluster.get("members", {}).values()),
        reverse=True,
    )[:10]
    largest_families = sorted(
        families,
        key=lambda family: sum(len(values) for values in family.get("members", {}).values()),
        reverse=True,
    )[:10]
    html_text = render_dashboard(summary, conflicts, largest_clusters, largest_families, benchmark_results)
    path = root / "run_quality_dashboard.html"
    path.write_text(html_text, encoding="utf-8")
    return path


def render_dashboard(summary, conflicts, largest_clusters, largest_families, benchmark_results=None):
    cards = [
        ("Products", summary.get("products_loaded", 0)),
        ("Exact Clusters", summary.get("clusters", 0)),
        ("Family Clusters", summary.get("family_clusters", 0)),
        ("Related Links", summary.get("related_edges", 0)),
        ("Review Queue", summary.get("review_edges", 0)),
        ("Unmatched", summary.get("unmatched_products", 0)),
        ("Candidates", summary.get("candidate_pairs", 0)),
        ("Labels Applied", summary.get("labels_applied", 0)),
        ("Embedding Pairs", summary.get("embedding_candidate_pairs", 0)),
        ("Recall Mode", summary.get("recall_mode", "balanced")),
        ("AI Tokens", summary.get("ai_total_tokens", 0)),
        ("AI Cache Hit Rate", summary.get("ai_cache_hit_rate", "n/a")),
        ("AI Promoted", summary.get("ai_promoted_edges", 0)),
        ("AI Related", summary.get("ai_related_edges", 0)),
        ("AI Blocked", summary.get("ai_blocked_promotions", 0)),
    ]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Run Quality Dashboard</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #f5f7f8; color: #1d252c; }}
    header {{ padding: 24px 32px; background: #153243; color: white; }}
    main {{ padding: 24px 32px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .metric, .panel {{ background: white; border: 1px solid #dfe5e8; border-radius: 8px; padding: 16px; }}
    .metric strong {{ display: block; font-size: 28px; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; }}
    th, td {{ text-align: left; border-bottom: 1px solid #e8edef; padding: 10px; }}
    h2 {{ margin-top: 28px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #e8f0f2; }}
  </style>
</head>
<body>
  <header>
    <h1>Run Quality Dashboard</h1>
    <div>Latest product matching run summary</div>
  </header>
  <main>
    <section class="grid">{''.join(metric_card(label, value) for label, value in cards)}</section>
    <h2>Conflict Distribution</h2>
    {counter_table(conflicts, ["Conflict", "Count"])}
    <h2>Largest Exact Clusters</h2>
    {cluster_table(largest_clusters)}
    <h2>Largest Families</h2>
    {cluster_table(largest_families)}
    <h2>Azure Benchmark</h2>
    {benchmark_table(benchmark_results, summary)}
  </main>
</body>
</html>"""


def metric_card(label, value):
    return f'<div class="metric"><span>{html.escape(str(label))}</span><strong>{html.escape(str(value))}</strong></div>'


def counter_table(counter, headers):
    rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{value}</td></tr>"
        for key, value in counter.most_common()
    )
    if not rows:
        rows = '<tr><td colspan="2">No conflicts recorded</td></tr>'
    return f"<table><thead><tr><th>{headers[0]}</th><th>{headers[1]}</th></tr></thead><tbody>{rows}</tbody></table>"


def cluster_table(clusters):
    rows = ""
    for cluster in clusters:
        size = sum(len(values) for values in cluster.get("members", {}).values())
        rows += (
            "<tr>"
            f"<td>{html.escape(str(cluster.get('cluster_id') or cluster.get('family_id')))}</td>"
            f"<td>{size}</td>"
            f"<td>{html.escape(str(cluster.get('canonical_title') or ''))}</td>"
            f"<td><span class=\"badge\">{html.escape(str(cluster.get('match_method') or cluster.get('relationship_type') or ''))}</span></td>"
            "</tr>"
        )
    if not rows:
        rows = '<tr><td colspan="4">No rows</td></tr>'
    return "<table><thead><tr><th>ID</th><th>Size</th><th>Title</th><th>Type</th></tr></thead><tbody>" + rows + "</tbody></table>"


def benchmark_table(benchmark_results, summary):
    if not benchmark_results:
        selected = summary.get("ai_selected_model")
        effort = summary.get("ai_reasoning_effort")
        if not selected:
            return '<div class="panel">Not run</div>'
        return (
            "<table><thead><tr><th>Selected Model</th><th>Reasoning</th></tr></thead><tbody>"
            f"<tr><td>{html.escape(str(selected))}</td><td>{html.escape(str(effort or ''))}</td></tr>"
            "</tbody></table>"
        )

    rows = ""
    for model in benchmark_results.get("models", []):
        selected = "yes" if model.get("deployment") == benchmark_results.get("selected_model") else ""
        rows += (
            "<tr>"
            f"<td>{html.escape(str(model.get('deployment') or ''))}</td>"
            f"<td>{html.escape(str(model.get('eligible')))}</td>"
            f"<td>{html.escape(str(model.get('reasoning_effort') or ''))}</td>"
            f"<td>{html.escape(str(model.get('schema_valid_rate') or ''))}</td>"
            f"<td>{html.escape(str(model.get('policy_violations') or 0))}</td>"
            f"<td>{html.escape(str(model.get('failures') or 0))}</td>"
            f"<td>{html.escape(str(model.get('latency_p50_ms') or ''))}</td>"
            f"<td>{html.escape(str(model.get('latency_p95_ms') or ''))}</td>"
            f"<td>{selected}</td>"
            "</tr>"
        )
    if not rows:
        rows = '<tr><td colspan="9">No benchmark rows</td></tr>'
    return (
        "<table><thead><tr>"
        "<th>Deployment</th><th>Eligible</th><th>Reasoning</th><th>Schema Rate</th>"
        "<th>Policy Violations</th><th>Failures</th><th>P50 ms</th><th>P95 ms</th><th>Selected</th>"
        "</tr></thead><tbody>"
        + rows
        + "</tbody></table>"
    )
