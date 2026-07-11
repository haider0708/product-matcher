"""Columnar stage artifacts (Parquet via polars).

Complex nested fields (attrs, identifiers, specifications) are stored as JSON
strings inside parquet columns: scalar columns stay natively queryable via
DuckDB while records round-trip losslessly.
"""

from pathlib import Path

import polars as pl

from .util import dumps, loads

_PRODUCT_JSON_FIELDS = (
    "title_tokens",
    "barcodes",
    "sku_set",
    "identifiers",
    "specifications",
    "attrs",
)

_PRODUCT_SCALAR_FIELDS = (
    "id",
    "shop",
    "url",
    "title",
    "title_source",
    "normalized_title",
    "title_fp",
    "brand",
    "raw_brand",
    "normalized_brand",
    "brand_source",
    "sku",
    "normalized_sku",
    "price",
    "old_price",
    "stock_status",
    "category",
    "overview",
    "dup_group_size",
    "source_row_index",
    "content_hash",
    "sku_trust",
)


def write_products(path, products):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {field: [p.get(field) for p in products] for field in _PRODUCT_SCALAR_FIELDS}
    for field in _PRODUCT_JSON_FIELDS:
        columns[field] = [dumps(p.get(field)) for p in products]
    frame = pl.DataFrame(columns, schema_overrides={"price": pl.Float64, "old_price": pl.Float64})
    frame.write_parquet(path, compression="zstd")
    return len(products)


def read_products(path):
    frame = pl.read_parquet(path)
    products = frame.to_dicts()
    for product in products:
        for field in _PRODUCT_JSON_FIELDS:
            product[field] = loads(product[field]) if product.get(field) else None
    return products


def write_candidates(path, pairs, stats):
    """pairs: {(left_id, right_id): {"sources": set, "emb_sim": float|None, "bm25": float|None}}"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    left, right, sources, emb, bm = [], [], [], [], []
    for (left_id, right_id), entry in pairs.items():
        left.append(left_id)
        right.append(right_id)
        sources.append(sorted(entry["sources"]))
        emb.append(entry.get("emb_sim"))
        bm.append(entry.get("bm25"))
    frame = pl.DataFrame(
        {"left_id": left, "right_id": right, "sources": sources, "emb_sim": emb, "bm25": bm},
        schema_overrides={"emb_sim": pl.Float32, "bm25": pl.Float32, "sources": pl.List(pl.String)},
    )
    frame.write_parquet(path, compression="zstd")
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(dumps({"stats": stats, "pairs": len(left)}), encoding="utf-8")
    return len(left)


def read_candidates(path):
    """Returns (pairs dict, stats dict) in the CandidateSet shape."""
    frame = pl.read_parquet(path)
    pairs = {}
    for left_id, right_id, sources, emb_sim, bm25 in frame.iter_rows():
        pairs[(left_id, right_id)] = {
            "sources": set(sources),
            "emb_sim": emb_sim,
            "bm25": bm25,
        }
    meta_path = Path(path).with_suffix(".meta.json")
    stats = loads(meta_path.read_text(encoding="utf-8"))["stats"] if meta_path.exists() else {}
    return pairs, stats


def write_pair_scores(path, rows):
    """Adjudication trail for every pair that got past cheap rule rejection.

    rows: iterables of dicts with keys:
      left_id, right_id, rule_confidence, rule_conflicts (list), reranker_score,
      classifier_prob, ai_relationship, ai_confidence, ai_model, final_route
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        rows,
        schema={
            "left_id": pl.String,
            "right_id": pl.String,
            "rule_confidence": pl.Float32,
            "rule_conflicts": pl.List(pl.String),
            "reranker_score": pl.Float32,
            "classifier_prob": pl.Float32,
            "ai_relationship": pl.String,
            "ai_confidence": pl.Float32,
            "ai_model": pl.String,
            "final_route": pl.String,
        },
    )
    frame.write_parquet(path, compression="zstd")
    return len(frame)


def write_clusters(path, clusters):
    """Flattened cluster membership: one row per (cluster, member)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cluster in clusters:
        for shop, members in cluster["members"].items():
            for member in members:
                rows.append(
                    {
                        "cluster_id": cluster["cluster_id"],
                        "canonical_title": cluster.get("canonical_title"),
                        "canonical_brand": cluster.get("canonical_brand"),
                        "cluster_size": cluster.get("size"),
                        "min_confidence": cluster.get("min_confidence"),
                        "shop": shop,
                        "product_id": member["id"],
                        "title": member.get("title"),
                        "url": member.get("url"),
                        "price": member.get("price"),
                        "stock_status": member.get("stock_status"),
                    }
                )
    frame = pl.DataFrame(
        rows,
        schema={
            "cluster_id": pl.String,
            "canonical_title": pl.String,
            "canonical_brand": pl.String,
            "cluster_size": pl.Int32,
            "min_confidence": pl.Float32,
            "shop": pl.String,
            "product_id": pl.String,
            "title": pl.String,
            "url": pl.String,
            "price": pl.Float64,
            "stock_status": pl.String,
        },
    )
    frame.write_parquet(path, compression="zstd")
    return len(frame)


def write_unmatched(path, unmatched):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        [
            {
                "product_id": row["id"],
                "shop": row["shop"],
                "title": row.get("title"),
                "url": row.get("url"),
                "brand": row.get("brand"),
                "price": row.get("price"),
                "reason": row.get("reason"),
                "best_neighbor_id": (row.get("best_neighbor") or {}).get("id"),
                "best_neighbor_similarity": (row.get("best_neighbor") or {}).get("similarity"),
            }
            for row in unmatched
        ],
        schema={
            "product_id": pl.String,
            "shop": pl.String,
            "title": pl.String,
            "url": pl.String,
            "brand": pl.String,
            "price": pl.Float64,
            "reason": pl.String,
            "best_neighbor_id": pl.String,
            "best_neighbor_similarity": pl.Float32,
        },
    )
    frame.write_parquet(path, compression="zstd")
    return len(frame)
