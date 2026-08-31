"""SQLite state store for the whole pipeline (candidate B)."""

import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..util import dumps, loads

LABEL_DECISIONS = {"exact_match", "same_family", "related", "reject", "skip"}

BAND_HIGH = 0.75
BAND_MID = 0.50

_MAX_SQL_VARS = 500

_LABEL_FIELDS = (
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
_LABEL_JOIN_SELECT = ", ".join(f"l.{name} AS label_{name}" for name in _LABEL_FIELDS)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL,
    meta_json    TEXT,
    summary_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);

CREATE TABLE IF NOT EXISTS checkpoints (
    key         TEXT NOT NULL,
    stage       TEXT NOT NULL,
    fingerprint TEXT,
    artifact    TEXT,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (key, stage)
);

CREATE TABLE IF NOT EXISTS training_pairs (
    pair_id       TEXT PRIMARY KEY,
    left_id       TEXT NOT NULL,
    right_id      TEXT NOT NULL,
    features_json TEXT NOT NULL,
    label         INTEGER NOT NULL,
    source        TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_training_source ON training_pairs(source);

CREATE TABLE IF NOT EXISTS labels (
    pair_id     TEXT PRIMARY KEY,
    left_id     TEXT,
    right_id    TEXT,
    decision    TEXT NOT NULL,
    reason      TEXT,
    reviewer    TEXT,
    reviewer_id TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_labels_decision ON labels(decision);
CREATE INDEX IF NOT EXISTS idx_labels_created ON labels(created_at);

CREATE TABLE IF NOT EXISTS review_queue (
    id              INTEGER PRIMARY KEY,
    run_id          TEXT,
    pair_id         TEXT NOT NULL UNIQUE,
    left_id         TEXT,
    right_id        TEXT,
    left_shop       TEXT,
    right_shop      TEXT,
    rule_confidence REAL,
    review_reason   TEXT,
    payload_json    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_queue_order ON review_queue(rule_confidence DESC, id);
CREATE INDEX IF NOT EXISTS idx_queue_reason ON review_queue(review_reason);
CREATE INDEX IF NOT EXISTS idx_queue_left_shop ON review_queue(left_shop);
CREATE INDEX IF NOT EXISTS idx_queue_right_shop ON review_queue(right_shop);

-- A frozen, stratified sample of pairs spanning EVERY route the pipeline takes --
-- including the ones it auto-accepted and never queued for review. The review queue
-- only ever holds pairs the pipeline was unsure about, so labelling it can measure the
-- uncertain band and nothing else; precision on the confident band stayed unmeasurable
-- until this table existed. Kept separate from review_queue so a pipeline re-run, which
-- replaces the queue wholesale, cannot disturb the sampling frame. Decisions still land
-- in `labels`, so they flow into the gold set and into the next run's routing.
CREATE TABLE IF NOT EXISTS ground_truth (
    id           INTEGER PRIMARY KEY,
    sample_id    TEXT NOT NULL,
    pair_id      TEXT NOT NULL UNIQUE,
    left_id      TEXT,
    right_id     TEXT,
    stratum      TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gt_stratum ON ground_truth(stratum);

CREATE TABLE IF NOT EXISTS ai_cache (
    cache_key      TEXT PRIMARY KEY,
    pair_id        TEXT,
    model          TEXT,
    prompt_version TEXT,
    payload_json   TEXT NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_ledger (
    id            INTEGER PRIMARY KEY,
    run_id        TEXT,
    model         TEXT NOT NULL,
    tier          TEXT,
    requests      INTEGER NOT NULL DEFAULT 0,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0.0,
    note          TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_run ON ai_ledger(run_id, model, tier);

CREATE TABLE IF NOT EXISTS model_windows (
    model         TEXT PRIMARY KEY,
    window_start  REAL NOT NULL,
    request_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_metrics (
    key          TEXT PRIMARY KEY,
    metrics_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""


# Kept separate from SCHEMA so the migration can rebuild the table from the same source
# rather than a second, drifting copy of the DDL.
_LEASE_SCHEMA = """
-- Who is currently working on which pair. Without this every reviewer opening the app
-- is served the same head of the same queue: with N reviewers the queue is worked N
-- times over and drains at 1/N of the apparent rate, and two of them racing on one
-- pair means the slower click silently overwrites the faster one.
-- Keyed on an opaque per-browser id, not the display name: names are client-supplied
-- and two people who both type "Ahmed" must still get disjoint work.
-- Leases expire so a reviewer who closes the tab does not strand their batch.
CREATE TABLE IF NOT EXISTS review_leases (
    pair_id     TEXT PRIMARY KEY,
    reviewer_id TEXT NOT NULL,
    reviewer    TEXT,
    expires_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_leases_reviewer ON review_leases(reviewer_id);
CREATE INDEX IF NOT EXISTS idx_leases_expires ON review_leases(expires_at);

-- "I cannot judge this one" is a fact about one reviewer, not about the pair. Storing
-- it in `labels` made it a verdict: the pair was excluded from everybody's pool for
-- good, counted as reviewed, and carried a meaningless decision into the next run.
CREATE TABLE IF NOT EXISTS review_skips (
    pair_id     TEXT NOT NULL,
    reviewer_id TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (pair_id, reviewer_id)
);
CREATE INDEX IF NOT EXISTS idx_skips_reviewer ON review_skips(reviewer_id);

-- A withdrawn decision has to travel. Import only ever adds rows, so without a record
-- that a label was deleted on the review host, an undo there never reaches the pipeline
-- and the decision the reviewer explicitly took back is still applied on the next run.
CREATE TABLE IF NOT EXISTS label_deletions (
    pair_id     TEXT PRIMARY KEY,
    reviewer_id TEXT,
    deleted_at  TEXT NOT NULL
);
"""

SCHEMA += _LEASE_SCHEMA


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateDB:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._facet_cache = None
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        # Order matters: SCHEMA builds an index over review_leases(reviewer_id), which
        # fails outright if an older shape of that table is still present.
        self._drop_outdated_tables()
        self._conn.executescript(SCHEMA)
        self._add_missing_columns()
        self._rehome_skips()

    def _columns(self, table):
        return {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}

    def _drop_outdated_tables(self):
        """Rebuild tables whose shape changed and whose contents are disposable.

        Leases are transient reservations, not results: an in-flight one is worth less
        than a correct schema and they expire within the hour regardless. Dropping is
        safer than patching column-by-column, which lets old shapes linger.
        """
        lease_columns = self._columns("review_leases")
        if lease_columns and "reviewer_id" not in lease_columns:
            self._conn.execute("DROP TABLE review_leases")

    def _add_missing_columns(self):
        """Add columns that post-date an existing state DB, keeping its rows.

        `CREATE TABLE IF NOT EXISTS` is a no-op on a database that already has the
        table, so a schema edit alone leaves a live DB one column short and every query
        against it fails at runtime instead of here. The 1 GB production database is
        not something to rebuild.
        """
        label_columns = self._columns("labels")
        if label_columns and "reviewer_id" not in label_columns:
            self._conn.execute("ALTER TABLE labels ADD COLUMN reviewer_id TEXT")

    def _rehome_skips(self):
        """Move skips that were recorded as labels into `review_skips`.

        Every one of them is currently holding a pair out of the queue for everybody
        and inflating the reviewed count. Leaving them in place would also carry a
        `skip` decision into the next pipeline run, where nothing knows what to do
        with it.

        Checked before it is run: this opens on every StateDB, including the pipeline's,
        and taking a write transaction each time would serialise readers for nothing.
        """
        if not self._conn.execute(
            "SELECT 1 FROM labels WHERE decision = 'skip' LIMIT 1"
        ).fetchone():
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO review_skips (pair_id, reviewer_id, created_at) "
                "SELECT pair_id, COALESCE(reviewer_id, ''), created_at "
                "FROM labels WHERE decision = 'skip'"
            )
            self._conn.execute("DELETE FROM labels WHERE decision = 'skip'")
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ---------------------------------------------------------------- plumbing

    def _query(self, sql, params=()):
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _write(self, sql, params=()):
        with self._lock:
            self._conn.execute(sql, params)

    def _write_many(self, sql, rows):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.executemany(sql, rows)
            except Exception:
                self._conn.rollback()
                raise
            self._conn.commit()

    def close(self):
        with self._lock:
            conn, self._conn = self._conn, None
            if conn is None:
                return
            try:
                conn.commit()
            except sqlite3.Error:
                pass
            conn.close()

    # ---------------------------------------------------------------- runs

    def create_run(self, meta=None):
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
        self._write(
            "INSERT INTO runs(run_id, created_at, status, meta_json) VALUES(?,?,?,?)",
            (run_id, _now(), "running", dumps(meta) if meta is not None else None),
        )
        return run_id

    def finish_run(self, run_id, status, summary=None):
        self._write(
            "UPDATE runs SET status=?, finished_at=?, summary_json=? WHERE run_id=?",
            (status, _now(), dumps(summary) if summary is not None else None, run_id),
        )

    def latest_run(self):
        rows = self._query("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1")
        if not rows:
            return None
        run = dict(rows[0])
        run["meta"] = loads(run["meta_json"]) if run["meta_json"] else {}
        run["summary"] = loads(run["summary_json"]) if run["summary_json"] else {}
        return run

    # ---------------------------------------------------------------- checkpoints

    def get_checkpoint(self, key, stage):
        rows = self._query("SELECT * FROM checkpoints WHERE key=? AND stage=?", (key, stage))
        return dict(rows[0]) if rows else None

    def set_checkpoint(self, key, stage, fingerprint, artifact):
        self._write(
            """INSERT INTO checkpoints(key, stage, fingerprint, artifact, updated_at)
               VALUES(?,?,?,?,?)
               ON CONFLICT(key, stage) DO UPDATE SET
                   fingerprint=excluded.fingerprint,
                   artifact=excluded.artifact,
                   updated_at=excluded.updated_at""",
            (key, stage, fingerprint, artifact, _now()),
        )

    # ---------------------------------------------------------------- training pairs

    def add_training_pairs(self, rows):
        if not rows:
            return 0
        now = _now()
        payload = [
            (pair_id, left_id, right_id, dumps(features), int(label), source, now, now)
            for pair_id, left_id, right_id, features, label, source in rows
        ]
        self._write_many(
            """INSERT INTO training_pairs
                   (pair_id, left_id, right_id, features_json, label, source, created_at, updated_at)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(pair_id) DO UPDATE SET
                   left_id=excluded.left_id,
                   right_id=excluded.right_id,
                   features_json=excluded.features_json,
                   label=excluded.label,
                   source=excluded.source,
                   updated_at=excluded.updated_at""",
            payload,
        )
        return len(payload)

    def count_training_pairs(self):
        return int(self._query("SELECT COUNT(*) AS n FROM training_pairs")[0]["n"])

    def load_training_pairs(self):
        rows = self._query("SELECT pair_id, features_json, label FROM training_pairs ORDER BY rowid")
        features = [loads(row["features_json"]) for row in rows]
        labels = [int(row["label"]) for row in rows]
        pair_ids = [row["pair_id"] for row in rows]
        return features, labels, pair_ids

    # ---------------------------------------------------------------- labels

    _SAVE_LABEL_SQL = """INSERT INTO labels
               (pair_id, left_id, right_id, decision, reason, reviewer, reviewer_id,
                created_at, updated_at)
           VALUES(?,?,?,?,?,?,?,?,?)
           ON CONFLICT(pair_id) DO UPDATE SET
               left_id=excluded.left_id,
               right_id=excluded.right_id,
               decision=excluded.decision,
               reason=excluded.reason,
               reviewer=excluded.reviewer,
               reviewer_id=excluded.reviewer_id,
               updated_at=excluded.updated_at"""

    def save_label(
        self, pair_id, left_id, right_id, decision, reason="", reviewer="human", reviewer_id=None
    ):
        now = _now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    self._SAVE_LABEL_SQL,
                    (pair_id, left_id, right_id, decision, reason, reviewer, reviewer_id, now, now),
                )
                # The pair is decided, so the lease has served its purpose. Left in place
                # it would keep counting against the batch and block the top-up. Same
                # transaction as the insert: a crash between the two would otherwise
                # leave a labelled pair reserved until it expired.
                self._conn.execute("DELETE FROM review_leases WHERE pair_id = ?", (pair_id,))
                # Deciding again supersedes an earlier undo of this pair; a retraction
                # left behind would delete the new decision on the next import.
                self._conn.execute("DELETE FROM label_deletions WHERE pair_id = ?", (pair_id,))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return pair_id

    def save_labels_unless_owned(self, rows, reviewer, reviewer_id):
        """Bulk-write labels, leaving other people's decisions alone.

        `save_label` is an unconditional upsert, which is right for one reviewer acting
        on one pair they are looking at. A cluster split writes up to MAX_SPLIT_EDGES of
        them in one click, sight unseen, so the same upsert silently replaced considered
        verdicts by other reviewers -- flipping the decision and re-crediting it to the
        splitter, with nothing in the response to say it had happened.

        `rows` is (pair_id, left_id, right_id, decision, reason). Returns
        (written, blocked): blocked pairs belong to somebody else and were not touched.
        """
        now = _now()
        written, blocked = 0, []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for pair, left, right, decision, reason in rows:
                    owner = self._conn.execute(
                        "SELECT reviewer, reviewer_id FROM labels WHERE pair_id = ?", (pair,)
                    ).fetchone()
                    if owner and owner["reviewer_id"] and owner["reviewer_id"] != reviewer_id:
                        blocked.append({"pair_id": pair, "owner": owner["reviewer"]})
                        continue
                    self._conn.execute(
                        self._SAVE_LABEL_SQL,
                        (pair, left, right, decision, reason, reviewer, reviewer_id, now, now),
                    )
                    self._conn.execute(
                        "DELETE FROM review_leases WHERE pair_id = ?", (pair,)
                    )
                    self._conn.execute(
                        "DELETE FROM label_deletions WHERE pair_id = ?", (pair,)
                    )
                    written += 1
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return written, blocked

    def record_decision(
        self, pair_id, left_id, right_id, decision, reason, reviewer, reviewer_id
    ):
        """Save a decision unless somebody else already made one. Atomic.

        Returns (saved, owner) where owner names the existing reviewer on a refusal.

        Checking `label_reviewer()` and then writing would be a check-then-act race:
        two reviewers reaching the same pair at the same moment both read "unlabelled",
        both write, and the slower click silently replaces the faster one with no trace
        that two people ever disagreed. The read and the write happen under one
        IMMEDIATE transaction so the loser is told, not overwritten.
        """
        now = _now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT reviewer, reviewer_id FROM labels WHERE pair_id = ?", (pair_id,)
                ).fetchall()
                if rows and rows[0]["reviewer_id"] and rows[0]["reviewer_id"] != reviewer_id:
                    self._conn.rollback()
                    return False, rows[0]["reviewer"]
                self._conn.execute(
                    self._SAVE_LABEL_SQL,
                    (pair_id, left_id, right_id, decision, reason, reviewer, reviewer_id, now, now),
                )
                self._conn.execute("DELETE FROM review_leases WHERE pair_id = ?", (pair_id,))
                self._conn.execute("DELETE FROM label_deletions WHERE pair_id = ?", (pair_id,))
                self._conn.commit()
                return True, reviewer
            except Exception:
                self._conn.rollback()
                raise

    def delete_label(self, pair_id, reviewer_id=None):
        """Undo a decision. Returns True if a label was actually removed.

        Labelling is a keyboard-speed activity and a misfire is a data error that
        outlives the session -- labels override the pipeline on the next run. Without
        an undo the only remedy is re-labelling from memory, which is worse.

        Passing `reviewer_id` scopes the undo to that reviewer's own decisions, so one
        person's stray keystroke cannot erase another's work.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if reviewer_id is None:
                    cursor = self._conn.execute(
                        "DELETE FROM labels WHERE pair_id = ?", (pair_id,)
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM labels WHERE pair_id = ? AND "
                        "(reviewer_id = ? OR reviewer_id IS NULL)",
                        (pair_id, reviewer_id),
                    )
                removed = cursor.rowcount > 0
                if removed:
                    # Same transaction as the delete: a withdrawal that is not recorded
                    # cannot travel back to the pipeline, and one recorded without the
                    # delete would retract a label that is still there.
                    self._conn.execute(
                        "INSERT OR REPLACE INTO label_deletions"
                        "(pair_id, reviewer_id, deleted_at) VALUES(?,?,?)",
                        (pair_id, reviewer_id, _now()),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            return removed

    def load_labels(self):
        rows = self._query(f"SELECT {', '.join(_LABEL_FIELDS)} FROM labels")
        return {row["pair_id"]: dict(row) for row in rows}

    def label_owner(self, pair_id):
        """(reviewer, reviewer_id) for a decided pair, or (None, None)."""
        rows = self._query(
            "SELECT reviewer, reviewer_id FROM labels WHERE pair_id = ?", (pair_id,)
        )
        return (rows[0]["reviewer"], rows[0]["reviewer_id"]) if rows else (None, None)

    def rename_reviewer(self, reviewer_id, name):
        """Put `name` on everything this browser has already decided.

        Two cases, one fix. Someone who labelled before the name gate existed is on
        record as "reviewer-4d20cd"; the moment they give a name, their earlier work
        should stop being anonymous rather than staying stranded forever. And someone
        who corrects "amine" to "Amine B." should be one person in the leaderboard, not
        two. The session id is the identity throughout, so both are the same update.

        Cluster splits are stored as "<name>:split" to keep bulk actions distinguishable
        from considered ones; the suffix is preserved rather than flattened away.
        """
        now = _now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "UPDATE labels SET reviewer = CASE WHEN reviewer LIKE '%:split' "
                    "THEN ? || ':split' ELSE ? END, updated_at = ? WHERE reviewer_id = ?",
                    (name, name, now, reviewer_id),
                )
                renamed = cursor.rowcount
                self._conn.execute(
                    "UPDATE review_leases SET reviewer = ? WHERE reviewer_id = ?",
                    (name, reviewer_id),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return renamed

    # ---------------------------------------------------------------- leases

    def lease_review_batch(self, reviewer_id, reviewer="", limit=25, ttl_minutes=45):
        """Hand one reviewer a private slice of the unlabelled queue.

        Keyed on the opaque per-browser `reviewer_id`, not the display name: names are
        client-supplied and two people who both type "Ahmed" must still get disjoint
        work.

        Returns their existing live lease first and only tops it up with fresh pairs,
        so a page refresh resumes the same batch instead of abandoning it and skipping
        ahead. Selection and insertion happen inside one IMMEDIATE transaction: two
        reviewers hitting this at the same instant must not be handed the same rows.
        """
        now = _now()
        expires = (datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)).isoformat(
            timespec="seconds"
        )
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM review_leases WHERE expires_at < ?", (now,))
                # A lease on a pair somebody has since labelled is dead weight; drop it
                # so the row is not counted against the reviewer's batch size.
                self._conn.execute(
                    "DELETE FROM review_leases WHERE pair_id IN (SELECT pair_id FROM labels)"
                )
                # Renew before topping up, not only when the batch is already full. A
                # reviewer working steadily calls this on every top-up, and the pairs
                # they still hold kept their original 45-minute expiry -- so the ones
                # they had not reached yet expired underneath them, went to somebody
                # else, and both people decided the same pair.
                self._conn.execute(
                    "UPDATE review_leases SET expires_at = ?, reviewer = ? WHERE reviewer_id = ?",
                    (expires, reviewer, reviewer_id),
                )
                held = [
                    row["pair_id"]
                    for row in self._conn.execute(
                        "SELECT pair_id FROM review_leases WHERE reviewer_id = ?", (reviewer_id,)
                    ).fetchall()
                ]
                shortfall = max(0, limit - len(held))
                if shortfall:
                    fresh = self._conn.execute(
                        # A pair this reviewer skipped goes back to the pool for other
                        # people but must not come round to them again.
                        "SELECT q.pair_id FROM review_queue q "
                        "LEFT JOIN labels l ON l.pair_id = q.pair_id "
                        "LEFT JOIN review_leases v ON v.pair_id = q.pair_id "
                        "LEFT JOIN review_skips s ON s.pair_id = q.pair_id "
                        "  AND s.reviewer_id = ? "
                        "WHERE l.pair_id IS NULL AND v.pair_id IS NULL AND s.pair_id IS NULL "
                        "ORDER BY q.rule_confidence DESC, q.id ASC LIMIT ?",
                        (reviewer_id, shortfall),
                    ).fetchall()
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO review_leases"
                        "(pair_id, reviewer_id, reviewer, expires_at) VALUES(?,?,?,?)",
                        [(row["pair_id"], reviewer_id, reviewer, expires) for row in fresh],
                    )
                    held.extend(row["pair_id"] for row in fresh)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        if not held:
            return []
        placeholders = ",".join("?" * len(held))
        rows = self._query(
            "SELECT pair_id, payload_json FROM review_queue "
            f"WHERE pair_id IN ({placeholders}) ORDER BY rule_confidence DESC, id ASC",
            held,
        )
        items = []
        for row in rows:
            item = loads(row["payload_json"])
            item["label"] = None  # leased rows are unlabelled by construction
            items.append(item)
        return items

    def skip_pair(self, pair_id, reviewer_id):
        """Pass a pair on: it leaves this reviewer's queue and returns to the pool.

        Deliberately not a label. A label is a verdict on the pair and excludes it from
        everyone's queue for good; "I cannot judge this one" says nothing about whether
        the two products match, and the next reviewer deserves the chance to say.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO review_skips (pair_id, reviewer_id, created_at) "
                    "VALUES(?,?,?)",
                    (pair_id, reviewer_id, _now()),
                )
                self._conn.execute(
                    "DELETE FROM review_leases WHERE pair_id = ? AND reviewer_id = ?",
                    (pair_id, reviewer_id),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def unskip_pair(self, pair_id, reviewer_id):
        """Undo a skip. Returns True if there was one to take back."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM review_skips WHERE pair_id = ? AND reviewer_id = ?",
                (pair_id, reviewer_id),
            )
            return cursor.rowcount > 0

    def release_lease(self, pair_id, reviewer_id=None):
        """Give a pair back to the pool. Skipping should not park it for 45 minutes."""
        if reviewer_id is None:
            self._write("DELETE FROM review_leases WHERE pair_id = ?", (pair_id,))
        else:
            self._write(
                "DELETE FROM review_leases WHERE pair_id = ? AND reviewer_id = ?",
                (pair_id, reviewer_id),
            )

    def lease_stats(self):
        rows = self._query(
            "SELECT COALESCE(reviewer, reviewer_id) AS reviewer, COUNT(*) AS n "
            "FROM review_leases WHERE expires_at >= ? GROUP BY 1 ORDER BY n DESC",
            (_now(),),
        )
        return [dict(row) for row in rows]

    def reviewer_leaderboard(self):
        """Labels per reviewer -- the point of naming them in the first place."""
        rows = self._query(
            "SELECT COALESCE(reviewer, '?') AS reviewer, COUNT(*) AS n, "
            "MAX(updated_at) AS last_at FROM labels GROUP BY reviewer ORDER BY n DESC"
        )
        return [dict(row) for row in rows]

    # ---------------------------------------------------------------- ground truth

    def replace_ground_truth(self, sample_id, items):
        """Install a new sampling frame, dropping any previous one."""
        rows = [
            (
                sample_id,
                item["pair_id"],
                item["left"]["id"],
                item["right"]["id"],
                item["stratum"],
                dumps(item),
                _now(),
            )
            for item in items
        ]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM ground_truth")
                self._conn.executemany(
                    """INSERT OR REPLACE INTO ground_truth
                           (sample_id, pair_id, left_id, right_id, stratum, payload_json, created_at)
                       VALUES(?,?,?,?,?,?,?)""",
                    rows,
                )
            except Exception:
                self._conn.rollback()
                raise
            self._conn.commit()
        return len(rows)

    def query_ground_truth(self, offset=0, limit=50, stratum=None, labeled=None):
        where, params = [], []
        if stratum:
            where.append("g.stratum = ?")
            params.append(stratum)
        if labeled is True:
            where.append("l.pair_id IS NOT NULL")
        elif labeled is False:
            where.append("l.pair_id IS NULL")
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = int(
            self._query(
                "SELECT COUNT(*) AS n FROM ground_truth g "
                "LEFT JOIN labels l ON l.pair_id = g.pair_id" + clause,
                params,
            )[0]["n"]
        )
        rows = self._query(
            f"SELECT g.payload_json, {_LABEL_JOIN_SELECT} FROM ground_truth g "
            "LEFT JOIN labels l ON l.pair_id = g.pair_id" + clause + " ORDER BY g.id ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        items = []
        for row in rows:
            item = loads(row["payload_json"])
            item["label"] = (
                None
                if row["label_pair_id"] is None
                else {name: row[f"label_{name}"] for name in _LABEL_FIELDS}
            )
            items.append(item)
        return items, total

    def ground_truth_stats(self):
        """Per-stratum progress, plus the confusion against what the pipeline decided.

        `pipeline_decision` is stored on each sampled pair, so agreement can be computed
        the moment a label lands -- this is the only place precision is measured against
        something other than a model.
        """
        rows = self._query(
            "SELECT g.stratum, g.payload_json, l.decision FROM ground_truth g "
            "LEFT JOIN labels l ON l.pair_id = g.pair_id"
        )
        strata = {}
        for row in rows:
            payload = loads(row["payload_json"])
            bucket = strata.setdefault(
                row["stratum"], {"stratum": row["stratum"], "total": 0, "labeled": 0, "agree": 0, "disagree": 0}
            )
            bucket["total"] += 1
            if row["decision"] is None or row["decision"] == "skip":
                continue
            bucket["labeled"] += 1
            # The pipeline said "matched" or it did not; `same_family` and `related` are
            # not exact matches, so they count as disagreement with a match decision.
            human_match = row["decision"] == "exact_match"
            if human_match == bool(payload.get("pipeline_matched")):
                bucket["agree"] += 1
            else:
                bucket["disagree"] += 1
        for bucket in strata.values():
            decided = bucket["agree"] + bucket["disagree"]
            bucket["agreement"] = round(bucket["agree"] / decided, 4) if decided else None
        return {
            "strata": sorted(strata.values(), key=lambda b: b["stratum"]),
            "total": sum(b["total"] for b in strata.values()),
            "labeled": sum(b["labeled"] for b in strata.values()),
        }

    # ---------------------------------------------------------------- review queue

    def replace_review_queue(self, run_id, items):
        rows = [
            (
                run_id,
                item["pair_id"],
                item["left"]["id"],
                item["right"]["id"],
                item["left"].get("shop"),
                item["right"].get("shop"),
                item.get("rule_confidence"),
                item.get("review_reason"),
                dumps(item),
            )
            for item in items
        ]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # One active queue by design: query_review_queue/review_queue_stats are not
                # run-scoped, so leaving the previous run's rows in place would serve a mix
                # of two runs. Human decisions are NOT lost -- they live in `labels`, keyed
                # by pair_id, and are re-joined on read. Only the working set is displaced,
                # and the count is returned so the caller can say so out loud.
                displaced = self._conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
                self._conn.execute("DELETE FROM review_queue")
                self._conn.executemany(
                    """INSERT OR REPLACE INTO review_queue
                           (run_id, pair_id, left_id, right_id, left_shop, right_shop,
                            rule_confidence, review_reason, payload_json)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
                # A reservation on a pair the new queue no longer contains is worse than
                # useless: `lease_review_batch` still counts it as held, so the shortfall
                # is zero and no top-up happens, while the batch it finally reads back
                # from review_queue is empty. The reviewer is locked out for good, not
                # until the lease expires. Skips are keyed the same way and are just as
                # meaningless once the pair is gone. Pairs that survived the replacement
                # keep both -- nobody loses a reservation they are still working on.
                self._conn.execute(
                    "DELETE FROM review_leases WHERE pair_id NOT IN "
                    "(SELECT pair_id FROM review_queue)"
                )
                self._conn.execute(
                    "DELETE FROM review_skips WHERE pair_id NOT IN "
                    "(SELECT pair_id FROM review_queue)"
                )
            except Exception:
                self._conn.rollback()
                raise
            self._conn.commit()
            # The facet breakdowns describe the queue that was just replaced.
            self._facet_cache = None
        return len(rows), displaced

    def query_review_queue(
        self, offset=0, limit=50, shop=None, reason=None, band=None, labeled=None, viewer_id=None
    ):
        """`viewer_id` marks rows another reviewer currently holds.

        The browse tab is a shared view by design -- filters and paging over the whole
        queue -- but its cards carry live decision buttons, so without this it invited
        two people to work the same pair and one of them to be refused on save.
        """
        where, params = [], []
        if reason:
            where.append("q.review_reason = ?")
            params.append(reason)
        if shop:
            where.append("(q.left_shop = ? OR q.right_shop = ?)")
            params.extend([shop, shop])
        if band == "high":
            where.append("q.rule_confidence >= ?")
            params.append(BAND_HIGH)
        elif band == "mid":
            where.append("q.rule_confidence >= ? AND q.rule_confidence < ?")
            params.extend([BAND_MID, BAND_HIGH])
        elif band == "low":
            where.append("q.rule_confidence < ?")
            params.append(BAND_MID)
        if labeled is True:
            where.append("l.pair_id IS NOT NULL")
        elif labeled is False:
            where.append("l.pair_id IS NULL")
        clause = (" WHERE " + " AND ".join(where)) if where else ""

        total = int(
            self._query(
                "SELECT COUNT(*) AS n FROM review_queue q "
                "LEFT JOIN labels l ON l.pair_id = q.pair_id" + clause,
                params,
            )[0]["n"]
        )
        rows = self._query(
            f"SELECT q.payload_json, {_LABEL_JOIN_SELECT}, v.reviewer AS lease_reviewer, "
            "v.reviewer_id AS lease_reviewer_id, v.expires_at AS lease_expires "
            "FROM review_queue q "
            "LEFT JOIN labels l ON l.pair_id = q.pair_id "
            "LEFT JOIN review_leases v ON v.pair_id = q.pair_id"
            + clause
            + " ORDER BY q.rule_confidence DESC, q.id ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
        now = _now()
        items = []
        for row in rows:
            item = loads(row["payload_json"])
            if row["label_pair_id"] is None:
                item["label"] = None
            else:
                item["label"] = {name: row[f"label_{name}"] for name in _LABEL_FIELDS}
            held_by_other = (
                row["lease_reviewer_id"]
                and row["lease_reviewer_id"] != viewer_id
                and (row["lease_expires"] or "") > now
            )
            item["reserved_by"] = row["lease_reviewer"] if held_by_other else None
            items.append(item)
        return items, total

    def review_queue_counts(self):
        """Just the two numbers the progress bar needs.

        Split out from `review_queue_stats` because it runs on every batch handout.
        The facet scans in the full version cost ~100ms on the 159k-row queue, and
        every reviewer waits behind every other one holding the write lock for them.
        """
        return {
            "total": int(self._query("SELECT COUNT(*) AS n FROM review_queue")[0]["n"]),
            "labeled": int(
                self._query(
                    "SELECT COUNT(*) AS n FROM review_queue q JOIN labels l ON l.pair_id = q.pair_id"
                )[0]["n"]
            ),
        }

    def _queue_facets(self):
        """Reason and shop breakdowns, memoised.

        These aggregate the whole queue -- the shop breakdown scans it twice through a
        UNION ALL -- but they depend only on which rows are IN the queue, and that
        changes exactly once per pipeline run. Recomputing them per request made the
        stats panel the slowest thing in the app under concurrency.
        """
        with self._lock:
            if self._facet_cache is None:
                self._facet_cache = {
                    "reasons": [
                        dict(row)
                        for row in self._query(
                            "SELECT review_reason AS reason, COUNT(*) AS n FROM review_queue "
                            "GROUP BY review_reason ORDER BY n DESC"
                        )
                    ],
                    "shops": [
                        dict(row)
                        for row in self._query(
                            "SELECT shop, COUNT(*) AS n FROM ("
                            "  SELECT left_shop AS shop FROM review_queue"
                            "  UNION ALL"
                            "  SELECT right_shop AS shop FROM review_queue"
                            ") GROUP BY shop ORDER BY n DESC"
                        )
                    ],
                }
            return self._facet_cache

    def review_queue_stats(self):
        counts = self.review_queue_counts()
        total, labeled = counts["total"], counts["labeled"]
        facets = self._queue_facets()
        decisions = self._query(
            "SELECT decision, COUNT(*) AS n FROM labels GROUP BY decision ORDER BY n DESC"
        )
        throughput = self._query(
            "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n FROM labels "
            "WHERE created_at >= date('now', '-14 day') GROUP BY day ORDER BY day DESC"
        )
        return {
            "total": total,
            "labeled": labeled,
            "reasons": facets["reasons"],
            "shops": facets["shops"],
            "decisions": [dict(row) for row in decisions],
            "throughput": [dict(row) for row in throughput],
        }

    # ---------------------------------------------------------------- ai cache

    def ai_cache_get_many(self, keys):
        unique = list(dict.fromkeys(keys))
        if not unique:
            return {}
        hits = {}
        for start in range(0, len(unique), _MAX_SQL_VARS):
            chunk = unique[start : start + _MAX_SQL_VARS]
            placeholders = ",".join("?" * len(chunk))
            rows = self._query(
                f"SELECT cache_key, payload_json FROM ai_cache WHERE cache_key IN ({placeholders})",
                chunk,
            )
            for row in rows:
                try:
                    hits[row["cache_key"]] = loads(row["payload_json"])
                except ValueError:
                    continue
        return hits

    def ai_cache_set_many(self, rows):
        if not rows:
            return 0
        now = _now()
        payload = [
            (cache_key, pair_id, model, prompt_version, dumps(value), now)
            for cache_key, pair_id, model, prompt_version, value in rows
        ]
        self._write_many(
            """INSERT INTO ai_cache
                   (cache_key, pair_id, model, prompt_version, payload_json, created_at)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   pair_id=excluded.pair_id,
                   model=excluded.model,
                   prompt_version=excluded.prompt_version,
                   payload_json=excluded.payload_json,
                   created_at=excluded.created_at""",
            payload,
        )
        return len(payload)

    # ---------------------------------------------------------------- ledger + quotas

    def add_ledger_entry(
        self, run_id, model, tier, requests, input_tokens, output_tokens, cost, note=None
    ):
        self._write(
            """INSERT INTO ai_ledger
                   (run_id, model, tier, requests, input_tokens, output_tokens, cost_usd, note, created_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                model,
                tier,
                int(requests),
                int(input_tokens),
                int(output_tokens),
                float(cost),
                note,
                _now(),
            ),
        )

    def consumption_by_model(self, run_id):
        rows = self._query(
            """SELECT model, tier,
                      COALESCE(SUM(requests), 0) AS requests,
                      COALESCE(SUM(input_tokens), 0) AS input_tokens,
                      COALESCE(SUM(output_tokens), 0) AS output_tokens,
                      COALESCE(SUM(cost_usd), 0.0) AS cost_usd
               FROM ai_ledger WHERE run_id = ?
               GROUP BY model, tier
               ORDER BY cost_usd DESC, requests DESC""",
            (run_id,),
        )
        return [
            {
                "model": row["model"],
                "tier": row["tier"],
                "requests": int(row["requests"]),
                "input_tokens": int(row["input_tokens"]),
                "output_tokens": int(row["output_tokens"]),
                "cost_usd": float(row["cost_usd"]),
            }
            for row in rows
        ]

    def total_spend(self):
        return float(self._query("SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM ai_ledger")[0]["total"])

    def take_window_slot(self, model, max_requests, window_seconds):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT window_start, request_count FROM model_windows WHERE model = ?", (model,)
                ).fetchone()
                now = time.time()
                start = row["window_start"] if row else now
                count = row["request_count"] if row else 0
                if now - start >= window_seconds:
                    self._upsert_window(model, now, 1)
                elif count >= max_requests:
                    self._conn.commit()
                    return False
                else:
                    self._upsert_window(model, start, count + 1)
            except Exception:
                self._conn.rollback()
                raise
            self._conn.commit()
            return True

    def _upsert_window(self, model, window_start, request_count):
        self._conn.execute(
            """INSERT INTO model_windows(model, window_start, request_count) VALUES(?,?,?)
               ON CONFLICT(model) DO UPDATE SET
                   window_start=excluded.window_start,
                   request_count=excluded.request_count""",
            (model, window_start, request_count),
        )

    # ---------------------------------------------------------------- eval metrics

    def save_eval_metrics(self, key, metrics):
        self._write(
            """INSERT INTO eval_metrics(key, metrics_json, created_at) VALUES(?,?,?)
               ON CONFLICT(key) DO UPDATE SET
                   metrics_json=excluded.metrics_json,
                   created_at=excluded.created_at""",
            (key, dumps(metrics), _now()),
        )
