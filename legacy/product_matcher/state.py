import csv
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .normalization import normalize_brand, normalize_sku, normalize_title


SCHEMA_VERSION = 1


class MatcherState:
    def __init__(self, path="matcher_state.sqlite"):
        self.path = Path(path)
        self.conn = None

    def connect(self):
        if self.conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path)
            self.conn.row_factory = sqlite3.Row
        return self.conn

    def init(self):
        conn = self.connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS products_snapshot (
                run_id TEXT NOT NULL,
                shop TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_hash TEXT NOT NULL,
                product_count INTEGER NOT NULL,
                PRIMARY KEY (run_id, shop)
            );
            CREATE TABLE IF NOT EXISTS pair_candidates (
                run_id TEXT NOT NULL,
                pair_key TEXT NOT NULL,
                decision TEXT,
                confidence REAL,
                method TEXT,
                relationship_type TEXT,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, pair_key)
            );
            CREATE TABLE IF NOT EXISTS clusters (
                run_id TEXT NOT NULL,
                cluster_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, cluster_id, relationship_type)
            );
            CREATE TABLE IF NOT EXISTS manual_labels (
                pair_key TEXT PRIMARY KEY,
                left_key TEXT NOT NULL,
                right_key TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT,
                reviewer TEXT,
                run_id TEXT,
                left_product_json TEXT NOT NULL,
                right_product_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ai_review_cache (
                cache_key TEXT PRIMARY KEY,
                pair_key TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                reasoning_effort TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS embedding_cache_meta (
                product_key TEXT PRIMARY KEY,
                product_hash TEXT NOT NULL,
                model_name TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        conn.commit()
        self.close()

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __del__(self):
        self.close()

    def create_run(self, summary=None):
        self.init()
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
        self.connect().execute(
            "INSERT INTO runs(run_id, created_at, summary_json) VALUES (?, ?, ?)",
            (run_id, now_iso(), json.dumps(summary or {}, ensure_ascii=False)),
        )
        self.connect().commit()
        self.close()
        return run_id

    def update_run_summary(self, run_id, summary):
        self.init()
        self.connect().execute(
            "UPDATE runs SET summary_json = ? WHERE run_id = ?",
            (json.dumps(summary, ensure_ascii=False), run_id),
        )
        self.connect().commit()
        self.close()

    def record_products_snapshot(self, run_id, shop, source_path, source_hash, product_count):
        self.init()
        self.connect().execute(
            """
            INSERT OR REPLACE INTO products_snapshot
            (run_id, shop, source_path, source_hash, product_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, shop, str(source_path), source_hash, product_count),
        )
        self.connect().commit()
        self.close()

    def latest_input_fingerprint(self):
        self.init()
        row = self.connect().execute(
            "SELECT summary_json FROM runs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        self.close()
        if not row:
            return None
        try:
            return json.loads(row["summary_json"]).get("input_fingerprint")
        except json.JSONDecodeError:
            return None

    def save_label(
        self,
        left_product,
        right_product,
        decision,
        reason="",
        reviewer="",
        run_id=None,
    ):
        self.init()
        left_key = product_key(left_product)
        right_key = product_key(right_product)
        pair_key = pair_key_from_products(left_product, right_product)
        timestamp = now_iso()
        self.connect().execute(
            """
            INSERT INTO manual_labels
            (pair_key, left_key, right_key, decision, reason, reviewer, run_id,
             left_product_json, right_product_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pair_key) DO UPDATE SET
                decision=excluded.decision,
                reason=excluded.reason,
                reviewer=excluded.reviewer,
                run_id=excluded.run_id,
                left_product_json=excluded.left_product_json,
                right_product_json=excluded.right_product_json,
                updated_at=excluded.updated_at
            """,
            (
                pair_key,
                left_key,
                right_key,
                decision,
                reason,
                reviewer,
                run_id,
                json.dumps(left_product, ensure_ascii=False),
                json.dumps(right_product, ensure_ascii=False),
                timestamp,
                timestamp,
            ),
        )
        self.connect().commit()
        self.close()
        return pair_key

    def load_labels(self):
        self.init()
        rows = self.connect().execute("SELECT * FROM manual_labels").fetchall()
        labels = {row["pair_key"]: dict(row) for row in rows}
        self.close()
        return labels

    def export_labels(self, root):
        self.init()
        root = Path(root)
        labels = list(self.load_labels().values())
        jsonl_path = root / "manual_labels.jsonl"
        csv_path = root / "manual_labels.csv"
        with jsonl_path.open("w", encoding="utf-8", newline="") as handle:
            for label in labels:
                handle.write(json.dumps(label, ensure_ascii=False) + "\n")
        fieldnames = [
            "pair_key",
            "decision",
            "reason",
            "reviewer",
            "run_id",
            "created_at",
            "updated_at",
            "left_key",
            "right_key",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for label in labels:
                writer.writerow({field: label.get(field, "") for field in fieldnames})

    def get_ai_cache(self, pair_key, model, prompt_version, reasoning_effort, schema_version):
        self.init()
        cache_key = ai_cache_key(pair_key, model, prompt_version, reasoning_effort, schema_version)
        row = self.connect().execute(
            "SELECT payload_json FROM ai_review_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        payload = json.loads(row["payload_json"]) if row else None
        self.close()
        return payload

    def set_ai_cache(self, pair_key, model, prompt_version, reasoning_effort, schema_version, payload):
        self.init()
        cache_key = ai_cache_key(pair_key, model, prompt_version, reasoning_effort, schema_version)
        self.connect().execute(
            """
            INSERT OR REPLACE INTO ai_review_cache
            (cache_key, pair_key, model, prompt_version, reasoning_effort, schema_version,
             payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                pair_key,
                model,
                prompt_version,
                reasoning_effort,
                schema_version,
                json.dumps(payload, ensure_ascii=False),
                now_iso(),
            ),
        )
        self.connect().commit()
        self.close()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def product_key(product):
    shop = str(product.get("shop") or "").strip().lower()
    sku = normalize_sku(product.get("sku"))
    if sku:
        return f"{shop}:sku:{sku}"
    identity = {
        "shop": shop,
        "brand": normalize_brand(product.get("brand")),
        "title": normalize_title(product.get("title")),
        "category": str(product.get("top_category") or "").lower(),
        "url": product.get("url") or "",
    }
    return f"{shop}:hash:{sha256_json(identity)}"


def pair_key_from_products(left_product, right_product):
    left_key = product_key(left_product)
    right_key = product_key(right_product)
    return "pair:" + sha256_text("||".join(sorted([left_key, right_key])))


def ai_cache_key(pair_key, model, prompt_version, reasoning_effort, schema_version):
    return "ai:" + sha256_text(
        "||".join([pair_key, str(model), str(prompt_version), str(reasoning_effort), str(schema_version)])
    )


def file_hash(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value):
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True))


def sha256_text(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()
