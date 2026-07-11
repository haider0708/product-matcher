"""`matcher report` and label export helpers."""

import csv

from rich.console import Console
from rich.table import Table

from .config import load_config
from .state.db import StateDB
from .util import write_jsonl


def print_report(config_path=None, console=None):
    console = console or Console()
    cfg = load_config(config_path)
    db = StateDB(cfg.state_db_path)
    try:
        run = db.latest_run()
        if not run:
            console.print("[yellow]No runs recorded yet. Use `matcher run` first.[/yellow]")
            return
        summary = run["summary"]
        console.print(f"[bold]Latest run:[/bold] {run['run_id']} ({run['status']})")

        table = Table(show_header=False, border_style="dim")
        table.add_column(style="bold")
        table.add_column(justify="right")
        for key in (
            "products",
            "candidate_pairs",
            "clusters",
            "matched_products",
            "families",
            "related_links",
            "review_queue",
            "unmatched",
            "ai_requests",
            "ai_cache_hits",
            "spend_usd",
            "duration",
        ):
            value = summary.get(key)
            if value is not None:
                table.add_row(key, f"{value:,}" if isinstance(value, int) else str(value))
        console.print(table)

        consumption = db.consumption_by_model(run["run_id"])
        if consumption:
            model_table = Table(title="Model Consumption", border_style="dim")
            for column in ("Model", "Tier", "Requests", "Tokens in", "Tokens out", "Cost"):
                model_table.add_column(column)
            for row in consumption:
                model_table.add_row(
                    row["model"],
                    row["tier"],
                    f"{row['requests']:,}",
                    f"{row['input_tokens']:,}",
                    f"{row['output_tokens']:,}",
                    f"${row['cost_usd']:.4f}",
                )
            console.print(model_table)
        console.print(f"All-time paid spend: ${db.total_spend():.4f}")
    finally:
        db.close()


def export_labels(cfg=None):
    cfg = cfg or load_config()
    db = StateDB(cfg.state_db_path)
    try:
        labels = list(db.load_labels().values())
    finally:
        db.close()

    out_dir = cfg.state_db_path.parent
    jsonl_path = out_dir / "labels_export.jsonl"
    csv_path = out_dir / "labels_export.csv"
    write_jsonl(jsonl_path, labels)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pair_id",
                "left_id",
                "right_id",
                "decision",
                "reason",
                "reviewer",
                "created_at",
                "updated_at",
            ],
        )
        writer.writeheader()
        for label in labels:
            writer.writerow({k: label.get(k, "") for k in writer.fieldnames})
    return [jsonl_path, csv_path]
