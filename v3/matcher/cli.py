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
    table = Table(title="Layer metrics (golden set)", border_style="dim")
    for column in ("Layer", "Support", "Decided", "Precision", "Recall", "F1"):
        table.add_column(column)
    for m in metrics:
        table.add_row(
            m["layer"],
            f"{m['support']:,}",
            f"{m.get('decided', 0):,}",
            _fmt_pct(m["precision"]),
            _fmt_pct(m["recall"]),
            _fmt_pct(m["f1"]),
        )
    console.print(table)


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


if __name__ == "__main__":
    app()
