"""DuckDB analytics over the parquet artifacts, feeding the HTML report."""

from pathlib import Path

import duckdb


def compute_analytics(artifact_dir):
    """Returns dict of analytics tables (lists of dicts) computed from parquet artifacts."""
    artifact_dir = Path(artifact_dir)
    clusters_path = artifact_dir / "clusters.parquet"
    unmatched_path = artifact_dir / "unmatched.parquet"
    products_path = artifact_dir / "products.parquet"
    result = {}

    with duckdb.connect() as conn:
        if products_path.exists() and clusters_path.exists():
            result["shop_coverage"] = _rows(
                conn.execute(
                    f"""
                    WITH totals AS (
                        SELECT shop, COUNT(*) AS products
                        FROM read_parquet('{products_path.as_posix()}')
                        GROUP BY shop
                    ),
                    matched AS (
                        SELECT shop, COUNT(DISTINCT product_id) AS matched
                        FROM read_parquet('{clusters_path.as_posix()}')
                        GROUP BY shop
                    )
                    SELECT t.shop,
                           t.products,
                           COALESCE(m.matched, 0) AS matched,
                           ROUND(100.0 * COALESCE(m.matched, 0) / t.products, 1) AS matched_pct
                    FROM totals t
                    LEFT JOIN matched m USING (shop)
                    ORDER BY matched_pct DESC, t.products DESC
                    """
                )
            )

        if clusters_path.exists():
            result["cluster_size_histogram"] = _rows(
                conn.execute(
                    f"""
                    SELECT cluster_size AS size, COUNT(DISTINCT cluster_id) AS clusters
                    FROM read_parquet('{clusters_path.as_posix()}')
                    GROUP BY cluster_size
                    ORDER BY cluster_size
                    """
                )
            )
            result["price_spread_top"] = _rows(
                conn.execute(
                    f"""
                    SELECT cluster_id,
                           ANY_VALUE(canonical_title) AS title,
                           COUNT(*) AS members,
                           MIN(price) AS min_price,
                           MAX(price) AS max_price,
                           ROUND(MAX(price) - MIN(price), 2) AS spread
                    FROM read_parquet('{clusters_path.as_posix()}')
                    WHERE price IS NOT NULL AND price > 0
                    GROUP BY cluster_id
                    HAVING COUNT(*) >= 3 AND MIN(price) > 0
                    ORDER BY spread DESC
                    LIMIT 15
                    """
                )
            )

        if unmatched_path.exists():
            result["unmatched_reasons"] = _rows(
                conn.execute(
                    f"""
                    SELECT reason, COUNT(*) AS products
                    FROM read_parquet('{unmatched_path.as_posix()}')
                    GROUP BY reason
                    ORDER BY products DESC
                    """
                )
            )

    return result


def _rows(cursor):
    columns = [desc[0] for desc in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]
