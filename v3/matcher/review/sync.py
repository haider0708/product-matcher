"""Move the review queue out to a review host and the reviewers' labels back.

The state DB is a gigabyte, almost all of it the AI cache and the training pairs --
data the review app never reads. `export_review_db` peels off the slice the app does
read so the upload is minutes rather than hours, and `import_labels` merges what the
reviewers produced back into the local DB so the next pipeline run applies it.

Merging is the part with teeth. Labels are the only human-authored data in the
project: an import that overwrote a local decision, or that quietly dropped a remote
one, would destroy work nobody can reconstruct. So a pair decided in both places and
decided DIFFERENTLY is reported as a conflict and left alone, never resolved by
whichever file happened to be newer.
"""

import shutil
import sqlite3
from pathlib import Path

# Everything the review app touches: the queue it hands out, the ground-truth sample
# under its second tab, the decisions, and the reservations that keep reviewers apart.
REVIEW_TABLES = ("review_queue", "ground_truth", "labels", "review_leases", "review_skips")

# Bulk that only the pipeline reads. ai_cache alone is 1.2M rows of paid Opus verdicts;
# shipping it to a public review host would be both slow and a needless exposure.
PIPELINE_ONLY_TABLES = (
    "ai_cache",
    "ai_ledger",
    "training_pairs",
    "checkpoints",
    "model_windows",
    "eval_metrics",
    "runs",
)

_LABEL_COLUMNS = (
    "pair_id",
    "left_id",
    "right_id",
    "decision",
    "reason",
    "reviewer",
    "reviewer_id",
    "created_at",
    "updated_at",
)


def _connect_ro(path):
    """Read-only handle, so an export can never modify the source database."""
    conn = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def export_review_db(source, destination):
    """Copy `source` to `destination` with the pipeline-only tables removed.

    Goes through sqlite3's own backup API rather than copying the file: the source is
    usually a live WAL database being written by a running server, and a plain file
    copy of one of those is a torn database.
    """
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for leftover in destination.parent.glob(destination.name + "*"):
        leftover.unlink()

    src = _connect_ro(source)
    dst = sqlite3.connect(str(destination))
    try:
        src.backup(dst)
    finally:
        src.close()

    dropped = []
    for table in PIPELINE_ONLY_TABLES:
        if dst.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone():
            rows = dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            dst.execute(f"DROP TABLE {table}")
            dropped.append((table, rows))
    # Reservations belong to the host that issued them; carrying stale ones across would
    # hide part of the queue on the new host until they timed out. Skips are keyed on
    # the same per-browser ids and are just as local.
    dst.execute("DELETE FROM review_leases")
    dst.execute("DELETE FROM review_skips")
    dst.commit()
    dst.execute("VACUUM")

    kept = {
        table: dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in REVIEW_TABLES
        if dst.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
    }
    dst.close()
    return {
        "path": destination,
        "bytes": destination.stat().st_size,
        "source_bytes": source.stat().st_size,
        "kept": kept,
        "dropped": dropped,
    }


def _fetch_labels(conn):
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(labels)")}
    if not columns:
        return {}
    # A DB written before reviewer_id existed still has usable labels; select what is
    # there and fill the rest, rather than refusing the import.
    selected = [name for name in _LABEL_COLUMNS if name in columns]
    rows = conn.execute(f"SELECT {', '.join(selected)} FROM labels").fetchall()
    return {
        row["pair_id"]: {name: (row[name] if name in selected else None) for name in _LABEL_COLUMNS}
        for row in rows
    }


def import_labels(state_db_path, incoming_path, apply=True):
    """Merge the labels from `incoming_path` into the local state DB.

    Returns a report: what was added, what was already identical, and which pairs two
    people decided differently. Conflicts are never auto-resolved -- with `apply` the
    local decision stands and the incoming one is listed for a human to settle.
    """
    incoming = _connect_ro(incoming_path)
    try:
        remote = _fetch_labels(incoming)
    finally:
        incoming.close()

    local_conn = sqlite3.connect(str(state_db_path))
    local_conn.row_factory = sqlite3.Row
    local_conn.execute("PRAGMA busy_timeout=30000")
    try:
        local = _fetch_labels(local_conn)
        new, identical, conflicts = [], [], []
        for pair, row in remote.items():
            existing = local.get(pair)
            if existing is None:
                new.append(row)
            elif existing["decision"] == row["decision"]:
                identical.append(pair)
            else:
                conflicts.append(
                    {
                        "pair_id": pair,
                        "local": {"decision": existing["decision"], "reviewer": existing["reviewer"]},
                        "incoming": {"decision": row["decision"], "reviewer": row["reviewer"]},
                    }
                )

        if apply and new:
            local_conn.execute("BEGIN IMMEDIATE")
            try:
                local_conn.executemany(
                    f"INSERT OR IGNORE INTO labels({', '.join(_LABEL_COLUMNS)}) "
                    f"VALUES({', '.join('?' * len(_LABEL_COLUMNS))})",
                    [tuple(row[name] for name in _LABEL_COLUMNS) for row in new],
                )
                local_conn.commit()
            except Exception:
                local_conn.rollback()
                raise
    finally:
        local_conn.close()

    return {
        "incoming_total": len(remote),
        "imported": len(new) if apply else 0,
        "would_import": len(new),
        "already_present": len(identical),
        "conflicts": conflicts,
        "applied": bool(apply),
    }


def stage_bundle(cfg, staging_dir):
    """Assemble everything the review host serves into one directory.

    The cluster browser and the stats panel read JSON from the output root, not the
    database, so a deployment that ships only the DB comes up with an empty cluster tab.
    """
    staging = Path(staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "state").mkdir(exist_ok=True)
    latest = staging / "output" / "latest"
    latest.mkdir(parents=True, exist_ok=True)

    report = export_review_db(cfg.state_db_path, staging / "state" / "review.sqlite")

    copied = []
    for name in ("matched_products.json", "run_summary.json"):
        source = cfg.output_root / "latest" / name
        if source.exists():
            shutil.copy2(source, latest / name)
            copied.append((name, (latest / name).stat().st_size))
    report["outputs"] = copied
    report["staging"] = staging
    return report
