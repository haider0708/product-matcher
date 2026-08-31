"""Product Matcher v3 command-line interface."""

import io
import sys

import typer
from rich.console import Console


def _force_utf8_stdio():
    """Windows consoles default to legacy code pages; force UTF-8 so Rich output is clean."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name)
        if isinstance(stream, io.TextIOWrapper) and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_force_utf8_stdio()

app = typer.Typer(
    name="matcher",
    help="Product Matcher v3 - exhaustive cross-shop retail product matching.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
console = Console()


@app.command()
def run(
    config: str = typer.Option(
        None, "--config", "-c", help="Path to YAML config (default: config/default.yaml)."
    ),
    shops: str = typer.Option(
        None, "--shops", help="Comma-separated shop names to limit the run (smoke tests)."
    ),
    limit: int = typer.Option(None, "--limit", help="Max products per shop (smoke tests)."),
    no_ai: bool = typer.Option(False, "--no-ai", help="Disable AI adjudication (rules + embeddings only)."),
    fresh: bool = typer.Option(False, "--fresh", help="Ignore stage checkpoints and recompute everything."),
    budget: float = typer.Option(None, "--budget", help="Override paid-spend budget in USD."),
):
    """Run the full matching pipeline."""
    from .deps import verify_dependencies
    from .pipeline import run_pipeline

    verify_dependencies()
    run_pipeline(
        config_path=config,
        shops=[item.strip() for item in shops.split(",")] if shops else None,
        limit_per_shop=limit,
        use_ai=not no_ai,
        fresh=fresh,
        budget_override=budget,
        console=console,
    )


@app.command()
def review(
    config: str = typer.Option(None, "--config", "-c"),
    host: str = typer.Option(None, "--host"),
    port: int = typer.Option(None, "--port"),
):
    """Start the human review web UI."""
    from .config import load_config
    from .review.server import serve

    cfg = load_config(config)
    serve(cfg, host=host or cfg.review.host, port=port or cfg.review.port)


@app.command()
def doctor(
    config: str = typer.Option(None, "--config", "-c"),
):
    """Check environment: data, GPU, dependencies, API key, and discovered AI models."""
    from .doctor import run_doctor

    run_doctor(config_path=config, console=console)


@app.command()
def report(
    config: str = typer.Option(None, "--config", "-c"),
):
    """Print the latest run summary and per-model consumption."""
    from .reporting import print_report

    print_report(config_path=config, console=console)


@app.command("eval")
def eval_command(
    config: str = typer.Option(None, "--config", "-c"),
):
    """Evaluate precision/recall/F1 of every adjudication layer against the golden set."""
    from rich.table import Table

    from .config import load_config
    from .evaluation import evaluate
    from .state.db import StateDB

    cfg = load_config(config)
    db = StateDB(cfg.state_db_path)
    try:
        metrics = evaluate(cfg, db)
    finally:
        db.close()
    if not metrics:
        console.print(
            "[yellow]Golden set is empty — run the pipeline first to bootstrap training pairs.[/yellow]"
        )
        raise typer.Exit(1)
    table = Table(title="Layer metrics", border_style="dim")
    for column in ("Layer", "Labels", "Support", "Decided", "Coverage", "Precision", "Recall", "F1"):
        table.add_column(column)
    for m in metrics:
        if "sweep" in m:
            continue
        # A blind layer decided nothing, so its blank precision means unmeasured, not
        # clean. Printing "-" there is how the reranker looked healthy for a whole run.
        precision = "[red]UNMEASURED[/red]" if m.get("blind") else _fmt_pct(m["precision"])
        table.add_row(
            m["layer"],
            m.get("label_tier", "gold"),
            f"{m['support']:,}",
            f"{m.get('decided', 0):,}",
            _fmt_pct(m.get("coverage")),
            precision,
            _fmt_pct(m["recall"]),
            _fmt_pct(m["f1"]),
        )
    console.print(table)

    for m in metrics:
        if "sweep" not in m:
            continue
        sweep = Table(
            title=f"Reranker accept threshold sweep ({m['label_tier']}, {m['support']:,} scored pairs)",
            border_style="dim",
        )
        for column in ("Threshold", "Accepted", "Share", "Precision", "False accepts"):
            sweep.add_column(column)
        for row in m["sweep"]:
            sweep.add_row(
                str(row["threshold"]),
                f"{row['accepted']:,}",
                _fmt_pct(row["accepted_share"]),
                _fmt_pct(row["precision"]),
                f"{row['false_accepts']:,}",
            )
        console.print(sweep)
        console.print(f"  [yellow]caveat:[/yellow] {m['selection_bias']}")

    for m in metrics:
        if m.get("note"):
            console.print(f"  [dim]{m['layer']}/{m.get('label_tier')}:[/dim] {m['note']}")


def _fmt_pct(value):
    return f"{value * 100:.1f}%" if value is not None else "-"


@app.command("benchmark-ai")
def benchmark_ai(
    config: str = typer.Option(None, "--config", "-c"),
    sample: int = typer.Option(50, "--sample", help="Pairs to sample per tier."),
):
    """Validate the live AI tiers: latency, JSON validity, token usage, cost projection."""
    from .benchmark import run_benchmark

    run_benchmark(config_path=config, sample_size=sample, console=console)


@app.command("groundtruth")
def groundtruth(
    config: str = typer.Option(None, "--config", "-c"),
    sample_id: str = typer.Option("gt-1", "--sample-id", help="Names the frame; also seeds selection."),
    near_misses: str = typer.Option(
        None, "--near-misses", help="JSON from the recall probe, for the wide_knn_unjudged stratum."
    ),
):
    """Draw a stratified sample for human labelling, spanning every pipeline route."""
    from rich.table import Table

    from .config import load_config
    from .groundtruth import build_sample
    from .state.db import StateDB
    from .util import read_json

    cfg = load_config(config)
    extra = read_json(near_misses) if near_misses else None
    db = StateDB(cfg.state_db_path)
    try:
        result = build_sample(cfg, db, sample_id=sample_id, extra_pairs=extra)
    finally:
        db.close()
    table = Table(title=f"Ground-truth frame {result['sample_id']} ({result['size']} pairs)", border_style="dim")
    for column in ("Stratum", "Population", "Requested", "Drawn"):
        table.add_column(column)
    for row in result["strata"]:
        drawn = f"{row['drawn']:,}"
        if row.get("shortfall"):
            drawn += f"  [yellow](short {row['shortfall']})[/yellow]"
        table.add_row(row["stratum"], f"{row['population']:,}", f"{row['requested']:,}", drawn)
    console.print(table)
    console.print("Label them in the review UI under the [bold]Ground truth[/bold] tab.")


@app.command("export-matches")
def export_matches(
    config: str = typer.Option(None, "--config", "-c"),
    out: str = typer.Option(None, "--out", help="Destination directory (default: v3/exports)."),
):
    """Write the matched products to stable JSON files at the project root."""
    from .config import load_config
    from .outputs.export_matches import export_matches as do_export

    cfg = load_config(config)
    for path, count in do_export(cfg, out):
        console.print(f"  {count:>9,}  {path}")


@app.command("export-labels")
def export_labels(
    config: str = typer.Option(None, "--config", "-c"),
):
    """Export human labels to JSONL/CSV next to the state DB."""
    from .config import load_config
    from .reporting import export_labels as do_export

    cfg = load_config(config)
    paths = do_export(cfg)
    for path in paths:
        console.print(f"Exported {path}")


@app.command("review-bundle")
def review_bundle(
    config: str = typer.Option(None, "--config", "-c"),
    out: str = typer.Option("dist/review", "--out", help="Staging directory for the bundle."),
):
    """Stage the review app's data for a review host: queue DB plus cluster JSON."""
    from .config import load_config
    from .review.sync import stage_bundle

    cfg = load_config(config)
    report = stage_bundle(cfg, cfg.resolve(out))
    mb = 1024 * 1024
    console.print(f"[bold]{report['staging']}[/bold]")
    console.print(
        f"  state/review.sqlite  {report['bytes'] / mb:>8,.1f} MB "
        f"(from {report['source_bytes'] / mb:,.1f} MB)"
    )
    for name, size in report["outputs"]:
        console.print(f"  output/latest/{name:<22} {size / mb:>8,.1f} MB")
    console.print("  kept: " + ", ".join(f"{t} {n:,}" for t, n in report["kept"].items()))
    console.print("  dropped: " + ", ".join(f"{t} {n:,}" for t, n in report["dropped"]))


@app.command("review-import")
def review_import(
    incoming: str = typer.Argument(..., help="Review DB brought back from the review host."),
    config: str = typer.Option(None, "--config", "-c"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report the merge without writing."),
):
    """Merge reviewer decisions from a review host back into the local state DB."""
    from .config import load_config
    from .review.sync import import_labels

    cfg = load_config(config)
    report = import_labels(cfg.state_db_path, incoming, apply=not dry_run)
    verb = "would import" if dry_run else "imported"
    console.print(
        f"{report['incoming_total']:,} incoming - {verb} {report['would_import']:,}, "
        f"{report['already_present']:,} already identical, "
        f"{len(report['conflicts']):,} conflicting"
    )
    for conflict in report["conflicts"][:20]:
        console.print(
            f"  [yellow]{conflict['pair_id']}[/yellow]: "
            f"local {conflict['local']['decision']} ({conflict['local']['reviewer']}) vs "
            f"incoming {conflict['incoming']['decision']} ({conflict['incoming']['reviewer']})"
        )
    if report["conflicts"]:
        console.print(
            "[yellow]Conflicts were left as-is: the local decision stands. "
            "Settle them in the review UI.[/yellow]"
        )


if __name__ == "__main__":
    app()
