import csv
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .normalization import normalize_brand, normalize_sku, normalize_title


SCHEMA_VERSION = 3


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
            CREATE TABLE IF NOT EXISTS ai_product_profile_cache (
                cache_key TEXT PRIMARY KEY,
                stable_id TEXT NOT NULL,
                product_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                reasoning_effort TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ai_pair_judgement_cache (
                cache_key TEXT PRIMARY KEY,
                pair_key TEXT NOT NULL,
                left_profile_hash TEXT NOT NULL,
                right_profile_hash TEXT NOT NULL,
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
            CREATE TABLE IF NOT EXISTS raw_products (
                product_key TEXT PRIMARY KEY,
                shop TEXT NOT NULL,
                raw_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS canonical_products (
                stable_id TEXT PRIMARY KEY,
                shop TEXT NOT NULL,
                product_hash TEXT NOT NULL,
                profile_input_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS duplicate_groups (
                group_key TEXT PRIMARY KEY,
                shop TEXT NOT NULL,
                canonical_stable_id TEXT NOT NULL,
                duplicate_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS identifiers (
                stable_id TEXT NOT NULL,
                family TEXT NOT NULL,
                normalized_value TEXT NOT NULL,
                reliability TEXT,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (stable_id, family, normalized_value)
            );
            CREATE TABLE IF NOT EXISTS extracted_facts (
                stable_id TEXT NOT NULL,
                fact_name TEXT NOT NULL,
                fact_value TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (stable_id, fact_name, fact_value)
            );
            CREATE TABLE IF NOT EXISTS retrieval_candidates (
                run_id TEXT NOT NULL,
                pair_key TEXT NOT NULL,
                source TEXT NOT NULL,
                rank INTEGER,
                similarity REAL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, pair_key, source)
            );
            CREATE TABLE IF NOT EXISTS pair_judgements (
                pair_key TEXT PRIMARY KEY,
                pair_hash TEXT NOT NULL,
                decision TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                confidence REAL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ai_cluster_audits (
                run_id TEXT NOT NULL,
                cluster_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, cluster_id, relationship_type)
            );
            CREATE TABLE IF NOT EXISTS run_stages (
                run_id TEXT NOT NULL,
                stage_name TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                summary_json TEXT NOT NULL,
                PRIMARY KEY (run_id, stage_name)
            );
            CREATE TABLE IF NOT EXISTS unmatched_products (
                run_id TEXT NOT NULL,
                stable_id TEXT NOT NULL,
                shop TEXT NOT NULL,
                reason TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (run_id, stable_id)
            );
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        conn.commit()
        self.close()

    def record_canonical_products(self, products):
        self.init()
        product_rows = []
        identifier_rows = []
        fact_rows = []
        for product in products:
            stable_id = product.get("stable_id") or product.get("id")
            if not stable_id:
                continue
            product_rows.append(
                (
                    stable_id,
                    product.get("shop", ""),
                    product.get("product_hash") or sha256_json(product),
                    product.get("profile_input_hash") or sha256_json(product),
                    json.dumps(product, ensure_ascii=False),
                    now_iso(),
                )
            )
            reliability = product.get("identifier_reliability") or {}
            for identifier in product.get("identifiers") or []:
                normalized = str(identifier.get("norm") or identifier.get("value") or "").strip()
                family = str(identifier.get("family") or identifier.get("type") or "").strip()
                if not normalized or not family:
                    continue
                identifier_rows.append(
                    (
                        stable_id,
                        family,
                        normalized,
                        reliability.get(family),
                        json.dumps(identifier, ensure_ascii=False),
                    )
                )
            for name, value in (product.get("variant_facts") or {}).items():
                values = value if isinstance(value, list) else [value]
                for item in values:
                    fact_rows.append(
                        (
                            stable_id,
                            str(name),
                            str(item),
                            json.dumps({"name": name, "value": item}, ensure_ascii=False),
                        )
                    )
        conn = self.connect()
        if product_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO canonical_products
                (stable_id, shop, product_hash, profile_input_hash, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                product_rows,
            )
        if identifier_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO identifiers
                (stable_id, family, normalized_value, reliability, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                identifier_rows,
            )
        if fact_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO extracted_facts
                (stable_id, fact_name, fact_value, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                fact_rows,
            )
        conn.commit()
        self.close()

    def record_retrieval_candidates(self, run_id, pairs):
        self.init()
        rows = []
        for index, item in enumerate(pairs, start=1):
            pair_key = item.get("pair_key")
            if not pair_key and item.get("left_product") and item.get("right_product"):
                pair_key = pair_key_from_products(item["left_product"], item["right_product"])
            if not pair_key:
                continue
            evidence = item.get("evidence") or {}
            sources = evidence.get("candidate_sources") or [evidence.get("candidate_source") or item.get("method") or "unknown"]
            for source in sources:
                rows.append(
                    (
                        run_id,
                        pair_key,
                        str(source),
                        index,
                        evidence.get("embedding_similarity") or evidence.get("similarity"),
                        json.dumps(item, ensure_ascii=False),
                    )
                )
        if rows:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO retrieval_candidates
                (run_id, pair_key, source, rank, similarity, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.connect().commit()
        self.close()

    def record_unmatched_products(self, run_id, products):
        self.init()
        rows = [
            (
                run_id,
                item.get("stable_id") or item.get("id"),
                item.get("shop", ""),
                item.get("unmatched_reason", "no_cross_shop_candidate"),
                json.dumps(item, ensure_ascii=False),
            )
            for item in products
            if item.get("stable_id") or item.get("id")
        ]
        if rows:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO unmatched_products
                (run_id, stable_id, shop, reason, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.connect().commit()
        self.close()

    def record_run_stage(self, run_id, stage_name, status, summary=None, started_at=None, finished_at=None):
        self.init()
        self.connect().execute(
            """
            INSERT OR REPLACE INTO run_stages
            (run_id, stage_name, status, started_at, finished_at, summary_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                stage_name,
                status,
                started_at,
                finished_at,
                json.dumps(summary or {}, ensure_ascii=False),
            ),
        )
        self.connect().commit()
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

    def record_pair_candidates(self, run_id, pairs):
        self.init()
        rows = []
        for item in pairs:
            if not item:
                continue
            pair_key = item.get("pair_key")
            if not pair_key and item.get("left_product") and item.get("right_product"):
                pair_key = pair_key_from_products(item["left_product"], item["right_product"])
            if not pair_key:
                pair_key = "pair:" + sha256_json(
                    {
                        "left_id": item.get("left_id"),
                        "right_id": item.get("right_id"),
                        "left_shop": item.get("left_shop"),
                        "right_shop": item.get("right_shop"),
                    }
                )
            rows.append(
                (
                    run_id,
                    pair_key,
                    item.get("decision"),
                    item.get("confidence"),
                    item.get("method"),
                    item.get("relationship_type") or item.get("ai_relationship_type"),
                    json.dumps(item, ensure_ascii=False),
                )
            )
        if rows:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO pair_candidates
                (run_id, pair_key, decision, confidence, method, relationship_type, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self.connect().commit()
        self.close()

    def record_clusters(self, run_id, clusters, relationship_type):
        self.init()
        rows = []
        for cluster in clusters:
            cluster_id = cluster.get("cluster_id") or cluster.get("family_id")
            if not cluster_id:
                continue
            rows.append(
                (
                    run_id,
                    cluster_id,
                    relationship_type,
                    json.dumps(cluster, ensure_ascii=False),
                )
            )
        if rows:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO clusters
                (run_id, cluster_id, relationship_type, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                rows,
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

    def get_product_profile_cache(self, stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version):
        self.init()
        cache_key = product_profile_cache_key(stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version)
        row = self.connect().execute(
            "SELECT payload_json FROM ai_product_profile_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        payload = json.loads(row["payload_json"]) if row else None
        self.close()
        return payload

    def set_product_profile_cache(self, stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version, payload):
        self.init()
        cache_key = product_profile_cache_key(stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version)
        self.connect().execute(
            """
            INSERT OR REPLACE INTO ai_product_profile_cache
            (cache_key, stable_id, product_hash, model, prompt_version, reasoning_effort,
             schema_version, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                stable_id,
                product_hash,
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

    def get_product_profile_cache_many(self, requests):
        self.init()
        lookup = {
            product_profile_cache_key(*request): request
            for request in requests
        }
        payloads = {}
        conn = self.connect()
        for keys in chunked(list(lookup), 500):
            placeholders = ",".join("?" for _ in keys)
            rows = conn.execute(
                f"SELECT cache_key, payload_json FROM ai_product_profile_cache WHERE cache_key IN ({placeholders})",
                keys,
            ).fetchall()
            for row in rows:
                payloads[lookup[row["cache_key"]]] = json.loads(row["payload_json"])
        self.close()
        return payloads

    def set_product_profile_cache_many(self, rows):
        self.init()
        values = [
            (
                product_profile_cache_key(stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version),
                stable_id,
                product_hash,
                model,
                prompt_version,
                reasoning_effort,
                schema_version,
                json.dumps(payload, ensure_ascii=False),
                now_iso(),
            )
            for stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version, payload in rows
        ]
        if values:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO ai_product_profile_cache
                (cache_key, stable_id, product_hash, model, prompt_version, reasoning_effort,
                 schema_version, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            self.connect().commit()
        self.close()

    def get_pair_judgement_cache(
        self,
        pair_key,
        left_profile_hash,
        right_profile_hash,
        model,
        prompt_version,
        reasoning_effort,
        schema_version,
    ):
        self.init()
        cache_key = pair_judgement_cache_key(
            pair_key,
            left_profile_hash,
            right_profile_hash,
            model,
            prompt_version,
            reasoning_effort,
            schema_version,
        )
        row = self.connect().execute(
            "SELECT payload_json FROM ai_pair_judgement_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        payload = json.loads(row["payload_json"]) if row else None
        self.close()
        return payload

    def set_pair_judgement_cache(
        self,
        pair_key,
        left_profile_hash,
        right_profile_hash,
        model,
        prompt_version,
        reasoning_effort,
        schema_version,
        payload,
    ):
        self.init()
        cache_key = pair_judgement_cache_key(
            pair_key,
            left_profile_hash,
            right_profile_hash,
            model,
            prompt_version,
            reasoning_effort,
            schema_version,
        )
        self.connect().execute(
            """
            INSERT OR REPLACE INTO ai_pair_judgement_cache
            (cache_key, pair_key, left_profile_hash, right_profile_hash, model,
             prompt_version, reasoning_effort, schema_version, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                pair_key,
                left_profile_hash,
                right_profile_hash,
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

    def get_pair_judgement_cache_many(self, requests):
        self.init()
        lookup = {
            pair_judgement_cache_key(*request): request
            for request in requests
        }
        payloads = {}
        conn = self.connect()
        for keys in chunked(list(lookup), 500):
            placeholders = ",".join("?" for _ in keys)
            rows = conn.execute(
                f"SELECT cache_key, payload_json FROM ai_pair_judgement_cache WHERE cache_key IN ({placeholders})",
                keys,
            ).fetchall()
            for row in rows:
                payloads[lookup[row["cache_key"]]] = json.loads(row["payload_json"])
        self.close()
        return payloads

    def set_pair_judgement_cache_many(self, rows):
        self.init()
        values = [
            (
                pair_judgement_cache_key(
                    pair_key,
                    left_profile_hash,
                    right_profile_hash,
                    model,
                    prompt_version,
                    reasoning_effort,
                    schema_version,
                ),
                pair_key,
                left_profile_hash,
                right_profile_hash,
                model,
                prompt_version,
                reasoning_effort,
                schema_version,
                json.dumps(payload, ensure_ascii=False),
                now_iso(),
            )
            for (
                pair_key,
                left_profile_hash,
                right_profile_hash,
                model,
                prompt_version,
                reasoning_effort,
                schema_version,
                payload,
            ) in rows
        ]
        if values:
            self.connect().executemany(
                """
                INSERT OR REPLACE INTO ai_pair_judgement_cache
                (cache_key, pair_key, left_profile_hash, right_profile_hash, model,
                 prompt_version, reasoning_effort, schema_version, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            self.connect().commit()
        self.close()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def chunked(values, size):
    for index in range(0, len(values), size):
        yield values[index : index + size]


def product_key(product):
    shop = str(product.get("shop") or "").strip().lower()
    stable_id = product.get("stable_id") or product.get("id")
    if stable_id:
        return f"{shop}:stable:{stable_id}"
    url = str(product.get("url") or "").strip().lower().rstrip("/")
    if url:
        return f"{shop}:url:{sha256_text(url)}"
    sku = normalize_sku(product.get("sku"))
    identity = {
        "shop": shop,
        "sku": sku,
        "brand": normalize_brand(product.get("brand")),
        "title": normalize_title(product.get("title")),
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


def product_profile_cache_key(stable_id, product_hash, model, prompt_version, reasoning_effort, schema_version):
    return "profile:" + sha256_text(
        "||".join([str(stable_id), str(product_hash), str(model), str(prompt_version), str(reasoning_effort), str(schema_version)])
    )


def pair_judgement_cache_key(
    pair_key,
    left_profile_hash,
    right_profile_hash,
    model,
    prompt_version,
    reasoning_effort,
    schema_version,
):
    left_hash, right_hash = sorted([str(left_profile_hash), str(right_profile_hash)])
    return "pair-ai:" + sha256_text(
        "||".join([str(pair_key), left_hash, right_hash, str(model), str(prompt_version), str(reasoning_effort), str(schema_version)])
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
