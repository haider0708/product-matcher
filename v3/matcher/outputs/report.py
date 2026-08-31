"""Self-contained HTML run report (no external assets)."""

import html


def _pct(value):
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "-"


def render_report(summary, consumption, clusters, families, review_queue, suspicious, analytics=None):
    analytics = analytics or {}
    cards = [
        ("Products", summary.get("products", 0)),
        ("Shops", summary.get("shops", 0)),
        ("Candidate pairs", summary.get("candidate_pairs", 0)),
        ("Exact clusters", summary.get("clusters", 0)),
        ("Matched products", summary.get("matched_products", 0)),
        ("Families", summary.get("families", 0)),
        ("Related links", summary.get("related_links", 0)),
        ("Review queue", summary.get("review_queue", 0)),
        ("Unmatched", summary.get("unmatched", 0)),
        ("AI judged", summary.get("ai_judged", 0)),
        ("AI cache hits", summary.get("ai_cache_hits", 0)),
        ("Tokens in/out", f"{summary.get('ai_input_tokens', 0):,} / {summary.get('ai_output_tokens', 0):,}"),
        ("Paid spend", f"${summary.get('spend_usd', 0):.4f}"),
        ("Duration", summary.get("duration", "-")),
        ("Recall sweeps", summary.get("recall_sweeps", 0)),
        ("Sweep pairs added", summary.get("sweep_pairs_added", 0)),
    ]

    model_rows = (
        "".join(
            "<tr>"
            f"<td>{html.escape(str(row.get('model')))}</td>"
            f"<td>{html.escape(str(row.get('tier')))}</td>"
            f"<td>{row.get('requests', 0):,}</td>"
            f"<td>{row.get('input_tokens', 0):,}</td>"
            f"<td>{row.get('output_tokens', 0):,}</td>"
            f"<td>${row.get('cost_usd', 0):.4f}</td>"
            "</tr>"
            for row in consumption
        )
        or '<tr><td colspan="6">No AI calls</td></tr>'
    )

    top_clusters = sorted(clusters, key=lambda c: c.get("size", 0), reverse=True)[:12]
    cluster_rows = (
        "".join(
            "<tr>"
            f"<td>{html.escape(c['cluster_id'])}</td>"
            f"<td>{c.get('size', 0)}</td>"
            f"<td>{len(c.get('shops', []))}</td>"
            f"<td>{html.escape(str(c.get('canonical_title') or ''))[:90]}</td>"
            f"<td>{c.get('min_confidence', 0)}</td>"
            "</tr>"
            for c in top_clusters
        )
        or '<tr><td colspan="5">None</td></tr>'
    )

    retriever_rows = (
        "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{v:,}</td></tr>"
            for k, v in sorted((summary.get("per_retriever_hits") or {}).items(), key=lambda kv: -kv[1])
        )
        or '<tr><td colspan="2">None</td></tr>'
    )

    suspicious_rows = (
        "".join(
            f"<tr><td>{html.escape(s['cluster_id'])}</td><td>{html.escape(', '.join(s['reasons']))}</td></tr>"
            for s in suspicious[:20]
        )
        or '<tr><td colspan="2">None</td></tr>'
    )

    coverage_rows = (
        "".join(
            "<tr>"
            f"<td>{html.escape(str(row['shop']))}</td>"
            f"<td>{row['products']:,}</td>"
            f"<td>{row['matched']:,}</td>"
            f"<td>{row['matched_pct']}%</td>"
            "</tr>"
            for row in analytics.get("shop_coverage", [])
        )
        or '<tr><td colspan="4">Not computed</td></tr>'
    )

    spread_rows = (
        "".join(
            "<tr>"
            f"<td>{html.escape(str(row['title'] or ''))[:80]}</td>"
            f"<td>{row['members']}</td>"
            f"<td>{row['min_price']:,.0f}</td>"
            f"<td>{row['max_price']:,.0f}</td>"
            f"<td>{row['spread']:,.0f}</td>"
            "</tr>"
            for row in analytics.get("price_spread_top", [])
        )
        or '<tr><td colspan="5">Not computed</td></tr>'
    )

    eval_rows = (
        "".join(
            # `blind` means the layer decided nothing on its label set, so its blank
            # precision is an absence of measurement, not an absence of errors. It is
            # spelled out in the row because that distinction is what the first run missed.
            f"<tr{' style=\"background:#fff4f4\"' if row.get('blind') else ''}>"
            f"<td>{html.escape(str(row.get('layer')))}"
            f"<span style=\"color:#8a99a8\"> / {html.escape(str(row.get('label_tier', 'gold')))}</span></td>"
            f"<td>{row.get('support', 0):,}</td>"
            f"<td>{_pct(row.get('coverage'))}</td>"
            f"<td>{'UNMEASURED' if row.get('blind') else _pct(row.get('precision'))}</td>"
            f"<td>{_pct(row.get('recall'))}</td>"
            f"<td>{_pct(row.get('f1'))}</td>"
            "</tr>"
            # Sweep rows carry a `sweep` table rather than a single score; they are written
            # to run_summary.json for analysis and skipped in this summary view.
            for row in (summary.get("eval_metrics") or [])
            if "sweep" not in row
        )
        or '<tr><td colspan="6">No golden set yet - run `matcher eval`</td></tr>'
    )

    metric_html = "".join(
        f'<div class="metric"><span>{html.escape(str(label))}</span><strong>{html.escape(str(value))}</strong></div>'
        for label, value in cards
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Matcher v3 Run Report - {html.escape(str(summary.get("run_id", "")))}</title>
<style>
  body {{ margin:0; font-family: 'Segoe UI', Arial, sans-serif; background:#f4f6f8; color:#1c262e; }}
  header {{ background:#12313f; color:#fff; padding:22px 32px; }}
  header h1 {{ margin:0 0 4px; font-size:22px; }}
  header div {{ color:#b9cdd6; font-size:13px; }}
  main {{ padding:24px 32px; max-width:1200px; margin:0 auto; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:12px; }}
  .metric {{ background:#fff; border:1px solid #dee5e9; border-radius:8px; padding:14px; }}
  .metric span {{ color:#5f7078; font-size:12px; font-weight:600; text-transform:uppercase; }}
  .metric strong {{ display:block; font-size:22px; margin-top:6px; }}
  h2 {{ margin:30px 0 10px; font-size:17px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border:1px solid #dee5e9; border-radius:8px; overflow:hidden; }}
  th,td {{ text-align:left; padding:9px 12px; border-bottom:1px solid #edf1f3; font-size:13px; }}
  th {{ background:#f0f4f6; color:#43555e; }}
</style>
</head>
<body>
<header>
  <h1>Product Matcher v3 &mdash; Run Report</h1>
  <div>{html.escape(str(summary.get("run_id", "")))} &middot; {html.escape(str(summary.get("finished_at", "")))}</div>
</header>
<main>
  <section class="grid">{metric_html}</section>
  <h2>Model Consumption</h2>
  <table><thead><tr><th>Model</th><th>Tier</th><th>Requests</th><th>Input tokens</th><th>Output tokens</th><th>Cost</th></tr></thead>
  <tbody>{model_rows}</tbody></table>
  <h2>Quality Metrics <span style="font-weight:400;color:#8a99a8">&mdash; gold = identifiers + human labels; silver_llm = Opus verdicts, not ground truth</span></h2>
  <table><thead><tr><th>Layer / labels</th><th>Support</th><th>Coverage</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
  <tbody>{eval_rows}</tbody></table>
  <h2>Per-Shop Match Coverage</h2>
  <table><thead><tr><th>Shop</th><th>Products</th><th>Matched</th><th>Coverage</th></tr></thead>
  <tbody>{coverage_rows}</tbody></table>
  <h2>Biggest Cross-Shop Price Spreads</h2>
  <table><thead><tr><th>Product</th><th>Members</th><th>Min</th><th>Max</th><th>Spread</th></tr></thead>
  <tbody>{spread_rows}</tbody></table>
  <h2>Retriever Contributions</h2>
  <table><thead><tr><th>Retriever</th><th>Pair hits</th></tr></thead><tbody>{retriever_rows}</tbody></table>
  <h2>Largest Clusters</h2>
  <table><thead><tr><th>ID</th><th>Products</th><th>Shops</th><th>Title</th><th>Min conf</th></tr></thead>
  <tbody>{cluster_rows}</tbody></table>
  <h2>Suspicious Clusters</h2>
  <table><thead><tr><th>ID</th><th>Reasons</th></tr></thead><tbody>{suspicious_rows}</tbody></table>
</main>
</body>
</html>"""
